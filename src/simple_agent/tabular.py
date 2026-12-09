"""Deterministic training and evaluation for tabular analysis."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from simple_agent.data_import import is_leading_zero_text
from simple_agent.forecast import FORECAST_METHODS, prepare_series, run_forecast


@dataclass(frozen=True)
class ExperimentConfig:
    target: str | None
    features: tuple[str, ...]
    task: str = "regression"
    split_mode: str = "random"  # random, group, or time
    split_column: str | None = None
    test_size: float = 0.2
    cv_folds: int = 3
    random_state: int = 42
    missing_policy: str = "fill"
    horizon: int | None = None


TASK_METHODS = {
    "regression": ("平均值基线", "岭回归", "随机森林", "极端随机树", "梯度提升树"),
    "classification": ("多数类基线", "逻辑回归", "随机森林", "梯度提升树"),
    "clustering": ("K-means", "层次聚类"),
    "forecasting": FORECAST_METHODS,
}


def experiment_key(file_bytes: bytes, config: ExperimentConfig) -> str:
    """Identify the exact input and choices that produced an experiment."""
    digest = hashlib.sha256(file_bytes)
    parameters = asdict(config)
    if parameters["horizon"] is None:
        parameters.pop("horizon")
    digest.update(json.dumps(parameters, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def assess_import(df: pd.DataFrame) -> dict:
    """Report observed facts and evidence without making cleaning decisions."""
    issues: list[dict] = []

    def add(kind, level, title, message, advice, fields=(), details=()):
        issues.append(
            {
                "kind": kind,
                "level": level,
                "title": title,
                "message": message,
                "advice": advice,
                "fields": list(fields),
                "details": list(details),
            }
        )

    if df.empty:
        add(
            "empty",
            "blocker",
            "没有可用记录",
            "整理后没有可用的数据行。",
            "检查源表是否只有空白单元格，调整后重新上传。",
        )

    numeric = df.select_dtypes(include="number").select_dtypes(exclude="bool")
    nonfinite = {
        str(column): int(
            (~np.isfinite(numeric[column].dropna().to_numpy(dtype=float))).sum()
        )
        for column in numeric.columns
    }
    nonfinite = {column: count for column, count in nonfinite.items() if count}
    if nonfinite:
        add(
            "nonfinite",
            "warning",
            "含无穷值",
            f"{len(nonfinite)} 个数值字段含无穷值，共 {sum(nonfinite.values())} 个单元格。",
            "当前模型无法使用这些取值；请修正源表后重新上传，或在下一步排除相关字段。",
            nonfinite,
            [{"字段": field, "无穷值数": count} for field, count in nonfinite.items()],
        )

    duplicate_rows = int(df.duplicated().sum()) if len(df.columns) else 0
    if duplicate_rows:
        add(
            "duplicates",
            "warning",
            "存在完全重复记录",
            f"有 {duplicate_rows} 行与此前某行的全部字段取值相同。",
            "先确认是重复录入还是真实重复观测，再决定是否保留；本页不自动删除。",
        )
    missing = df.isna().sum() if len(df.columns) else pd.Series(dtype=int)
    missing_fields = [str(column) for column, count in missing.items() if count]
    high_missing = [
        column for column in missing_fields if missing[column] / max(len(df), 1) >= 0.5
    ]
    if missing_fields:
        add(
            "missing",
            "warning",
            "存在空值",
            f"{len(missing_fields)} 个字段共 {int(missing.sum())} 个空值单元格。"
            + (
                f"其中 {len(high_missing)} 列的空值比例达到 50% 或以上。"
                if high_missing
                else ""
            ),
            "查看缺失分布，结合字段用途决定保留、修正或填补；建模填补仅在训练数据中拟合。",
            missing_fields,
            [
                {
                    "字段": column,
                    "空值数": int(missing[column]),
                    "空值比例": f"{missing[column] / max(len(df), 1):.1%}",
                }
                for column in missing_fields
            ],
        )

    constants, empty_fields = [], []
    for column in df:
        series = df[column]
        distinct = series.nunique(dropna=True)
        if distinct == 0:
            empty_fields.append(str(column))
        elif distinct == 1:
            constants.append(
                {
                    "字段": str(column),
                    "唯一非空取值": str(series.dropna().iloc[0]),
                    "非空记录数": int(series.notna().sum()),
                    "空值数": int(series.isna().sum()),
                }
            )
    if empty_fields:
        add(
            "empty_field",
            "info",
            "部分字段没有非空取值",
            f"{len(empty_fields)} 个字段的全部记录为空。",
            "当前无法从这些字段获得观测信息，可补充数据或在后续任务中排除。",
            empty_fields,
            [{"字段": field, "空值数": len(df)} for field in empty_fields],
        )
    if constants:
        one = constants[0]
        title = (
            f"{one['字段']} 的取值没有变化"
            if len(constants) == 1
            else f"{len(constants)} 个字段的取值没有变化"
        )
        message = (
            f"{one['非空记录数']} 条非空记录的取值均为「{one['唯一非空取值']}」；空值 {one['空值数']} 个。"
            if len(constants) == 1
            else "这些字段各自只有一种非空取值，具体值、非空记录数与空值数见字段明细。"
        )
        add(
            "constant",
            "info",
            title,
            message,
            "作为预测输入时通常不能区分样本；是否保留取决于字段用途，可在下一步选择使用的字段。",
            [row["字段"] for row in constants],
            constants,
        )

    high_cardinality = [
        str(column)
        for column in df.select_dtypes(exclude="number")
        if df[column].nunique(dropna=True) > 100
    ]
    if high_cardinality:
        add(
            "cardinality",
            "info",
            "部分字段的不同取值较多",
            f"{len(high_cardinality)} 个非数值字段各有超过 100 个不同取值。",
            "可能是编号、时间或自由文本；查看频数后结合字段含义决定用途。",
            high_cardinality,
            [
                {"字段": column, "不同取值数": int(df[column].nunique(dropna=True))}
                for column in high_cardinality
            ],
        )

    column_summary, numeric_summary, categorical_summary = [], [], []
    for column in df:
        series = df[column]
        column_summary.append(
            {
                "列名": str(column),
                "类型": str(series.dtype),
                "非空数": int(series.notna().sum()),
                "缺失率": float(series.isna().mean()),
                "不同值数": int(series.nunique(dropna=True)),
            }
        )
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(
            series
        ):
            finite = series.replace([np.inf, -np.inf], np.nan).dropna()
            if finite.empty:
                continue
            q1, median, q3 = finite.quantile([0.25, 0.5, 0.75])
            iqr = q3 - q1
            outliers = int(
                ((finite < q1 - 1.5 * iqr) | (finite > q3 + 1.5 * iqr)).sum()
            )
            numeric_summary.append(
                {
                    "列名": str(column),
                    "均值": float(finite.mean()),
                    "标准差": float(finite.std()) if len(finite) > 1 else np.nan,
                    "最小值": float(finite.min()),
                    "25%": float(q1),
                    "中位数": float(median),
                    "75%": float(q3),
                    "最大值": float(finite.max()),
                    "IQR 可疑值数": outliers,
                }
            )
        else:
            counts = series.value_counts(dropna=True)
            categorical_summary.append(
                {
                    "列名": str(column),
                    "最常见值": str(counts.index[0]) if not counts.empty else "",
                    "出现次数": int(counts.iloc[0]) if not counts.empty else 0,
                    "不同值数": int(series.nunique(dropna=True)),
                }
            )
    tails = [row for row in numeric_summary if row["IQR 可疑值数"] > 0]
    if tails:
        add(
            "tails",
            "info",
            "部分数值字段存在分布尾部取值",
            f"{len(tails)} 个数值字段被四分位距（IQR）规则标记；这是字段数量，不是错误记录数。",
            "这些取值可能是真实极端观测。先查看分布，再结合数据来源判断是否需要处理。",
            [row["列名"] for row in tails],
            [{"字段": row["列名"], "尾部取值数": row["IQR 可疑值数"]} for row in tails],
        )

    return {
        "status": "blocked"
        if any(item["level"] == "blocker" for item in issues)
        else "review"
        if any(item["level"] == "warning" for item in issues)
        else "ready",
        "issues": issues,
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "duplicate_rows": duplicate_rows,
        "missing_cells": int(missing.sum()),
        "nonfinite_by_column": nonfinite,
        "column_summary": column_summary,
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
    }


def inspect_import(snapshot: dict) -> dict:
    """Add conservative reading doubts and source field metadata to quality facts."""
    df, raw = snapshot["df"], snapshot["read_df"]
    report = assess_import(df)
    profiles = []
    markers = {"na", "null", "nan"}
    for field in snapshot["fields"]:
        name = field["name"]
        values = raw[name].dropna()
        present = values[
            ~values.map(lambda value: isinstance(value, str) and not value.strip())
        ]
        doubts = []
        strings = present[present.map(lambda value: isinstance(value, str))]
        leading = strings[strings.map(is_leading_zero_text)]
        tokens = strings[
            strings.map(
                lambda value: (
                    value.strip().lower() in markers
                    and value.strip().casefold()
                    not in {
                        item.casefold()
                        for item in snapshot["settings"]["missing_markers"]
                    }
                )
            )
        ]
        numeric_like = pd.to_numeric(present, errors="coerce").notna()
        cases = []
        if (
            len(leading)
            and field["field_id"] not in snapshot["settings"]["text_columns"]
        ):
            cases.append(
                (
                    "leading_zero",
                    "info",
                    "含前导零，已保留文本",
                    f"{name} 有 {len(leading)} 条取值含前导零，例如「{leading.iloc[0]}」。",
                    "当前按文本保留原表示；是否用于建模由第二步决定。",
                )
            )
            doubts.append("前导零已保留")
        if len(tokens):
            cases.append(
                (
                    "missing_marker",
                    "warning",
                    "存在未确认的缺失标记",
                    f"{name} 有 {len(tokens)} 条 NA／NULL 等文本，当前未当作空值。",
                    "查看读取后记录；若这些确实表示缺失，可在“调整读取方式”中确认缺失标记后重新读取。",
                )
            )
            doubts.append("缺失标记待确认")
        if 0 < numeric_like.sum() < len(present) and not len(tokens):
            cases.append(
                (
                    "mixed_numeric",
                    "warning",
                    "数值与其他内容混合",
                    f"{name} 的非空内容中 {int(numeric_like.sum())} 条可解析为数字，另有 {int((~numeric_like).sum())} 条其他内容。",
                    "这可能是合法文本或录入差异。先看样例，不自动改成数值；需要时修正源文件。",
                )
            )
            doubts.append("内容混合")
        for kind, level, title, message, advice in cases:
            report["issues"].append(
                {
                    "kind": kind,
                    "level": level,
                    "title": f"{name} · {title}",
                    "message": message,
                    "advice": advice,
                    "fields": [name] if field["kept"] else [],
                    "details": [],
                }
            )
        if field["kept"]:
            series = df[name]
            if pd.api.types.is_datetime64_any_dtype(series):
                dtype = "日期／时间"
            elif (
                series.dropna()
                .map(lambda value: isinstance(value, (bool, np.bool_)))
                .all()
                and series.notna().any()
            ):
                dtype = "布尔"
            elif pd.api.types.is_numeric_dtype(series):
                dtype = "数值"
            else:
                dtype = "文本／其他"
            nonempty, missing, distinct = (
                int(series.notna().sum()),
                int(series.isna().sum()),
                int(series.nunique(dropna=True)),
            )
        else:
            dtype, nonempty, missing, distinct = "全空字段", 0, len(raw), 0
        profiles.append(
            {
                "字段": name,
                "源列": field["source_column"],
                "读取类型": dtype,
                "非空数": nonempty,
                "空值数": missing,
                "空值率": f"{missing / max(len(df) if field['kept'] else len(raw), 1):.1%}",
                "不同值数": distinct,
                "数值／日期范围": (
                    f"{series.min()} – {series.max()}"
                    if field["kept"]
                    and dtype in {"数值", "日期／时间"}
                    and series.notna().any()
                    else "—"
                ),
                "样例（读取后）": " / ".join(str(value) for value in present.head(3)),
                "类型提示": "；".join(doubts) or "—",
                "状态": "保留" if field["kept"] else "忽略全空列",
            }
        )
    if len(raw.columns) == 1 and snapshot["resolved_settings"]["delimiter"] == ",":
        examples = [str(raw.columns[0]), *(str(value) for value in raw.iloc[:5, 0])]
        if any(";" in value or "\t" in value or "|" in value for value in examples):
            report["issues"].append(
                {
                    "kind": "delimiter_hint",
                    "level": "warning",
                    "title": "请确认单列读取结果",
                    "message": "当前读为一列，但内容中含分号、制表符或竖线。",
                    "advice": "如果本来就是单列文本，可继续探索；如果预期多列，请调整分隔符后重读。",
                    "fields": [],
                    "details": [],
                }
            )
    report["field_profiles"] = profiles
    if (
        any(item["level"] == "warning" for item in report["issues"])
        and report["status"] != "blocked"
    ):
        report["status"] = "review"
    return report


def inspect_table(df: pd.DataFrame, target: str | None = None) -> dict:
    """Return observed facts. Warnings are suggestions, not hidden edits."""
    missing = df.isna().sum()
    facts = {
        "rows": int(len(df)),
        "columns": [str(column) for column in df.columns],
        "missing_by_column": {
            str(column): int(count) for column, count in missing.items() if count
        },
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_columns": [
            str(column) for column in df.select_dtypes(include="number").columns
        ],
        "warnings": [],
    }
    if len(df) < 30:
        facts["warnings"].append("少于 30 行，留出集成绩可能很不稳定。")
    if facts["duplicate_rows"]:
        facts["warnings"].append("存在完全重复的行，请确认这些行是否代表独立样本。")
    if target is not None:
        if target not in df:
            raise ValueError(f"目标列 {target!r} 不在表格中。")
        facts["target"] = target
        facts["target_missing_rows"] = int(df[target].isna().sum())
        facts["target_distinct_values"] = int(df[target].nunique(dropna=True))
        if facts["target_missing_rows"]:
            facts["warnings"].append("目标值为空的行会在训练前排除，并记录数量。")
        if not pd.api.types.is_numeric_dtype(df[target]):
            facts["warnings"].append("当前可运行任务是数值回归，请选择数值目标列。")
        elif facts["target_distinct_values"] < 5:
            facts["warnings"].append("目标列不同值较少，请确认这确实是回归任务。")
    return facts


def _add_source_positions(
    output: pd.DataFrame, indices: pd.Index, row_map: pd.DataFrame | None
) -> None:
    if row_map is None:
        return
    trace = row_map.loc[
        indices,
        ["record_id", "source_position", "source_row", "source_row_end", "sheet"],
    ]
    for column in trace:
        output[column] = trace[column].to_numpy()


def _supervised_data(df: pd.DataFrame, config: ExperimentConfig) -> tuple:
    usable = df.dropna(subset=[config.target])
    if len(usable) < 30:
        raise ValueError(f"有历史结果的记录只有 {len(usable)} 行，当前至少需要 30 行。")
    if usable[config.target].nunique() < 2:
        raise ValueError("历史结果只有一种取值，无法比较预测方法。")
    train_idx, test_idx = _holdout_indices(usable, config)
    folds = _training_folds(usable.iloc[train_idx], config)
    if config.task == "classification":
        labels = usable[config.target].iloc[train_idx]
        if usable[config.target].iloc[test_idx].nunique() != 2 or any(
            labels.iloc[train].nunique() != 2 or labels.iloc[valid].nunique() != 2
            for train, valid in folds
        ):
            raise ValueError(
                "当前划分无法让每份训练和验证数据都包含两个类别。请补充记录或调整划分。"
            )
    elif len(test_idx) < 2 or any(len(valid) < 2 for _, valid in folds):
        raise ValueError("当前划分的验证或留出记录太少，请补充记录或调整划分。")
    return usable, train_idx, test_idx, folds


def _candidate_models(config: ExperimentConfig) -> list:
    seed = config.random_state
    if config.task == "classification":
        return [
            (DummyClassifier(strategy="most_frequent"), False),
            (LogisticRegression(max_iter=1000, random_state=seed), True),
            (
                RandomForestClassifier(n_estimators=80, random_state=seed, n_jobs=1),
                False,
            ),
            (GradientBoostingClassifier(n_estimators=60, max_depth=2, random_state=seed), False),
        ]
    return [
        (DummyRegressor(strategy="mean"), False),
        (Ridge(alpha=1.0), True),
        (RandomForestRegressor(n_estimators=80, random_state=seed, n_jobs=1), False),
        (ExtraTreesRegressor(n_estimators=80, random_state=seed, n_jobs=1), False),
        (GradientBoostingRegressor(n_estimators=60, max_depth=2, random_state=seed), False),
    ]


def _run_supervised(df: pd.DataFrame, config: ExperimentConfig, row_map) -> dict:
    _validate_config(df, config)
    usable, train_idx, test_idx, folds = _supervised_data(df, config)
    x = usable.loc[:, list(config.features)]
    y = usable[config.target].to_numpy()
    classification = config.task == "classification"
    if classification:
        y, categories = pd.factorize(y)
        classes = [str(value) for value in categories]
    x_train, x_test = x.iloc[train_idx], x.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    scoring = (
        {"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy"}
        if classification
        else {
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        }
    )
    selection = "cv_balanced_accuracy" if classification else "cv_mae"
    comparison, pipelines = [], {}
    for name, (estimator, scale) in zip(
        TASK_METHODS[config.task], _candidate_models(config), strict=True
    ):
        pipeline = Pipeline(
            [("preprocess", _preprocessor(x_train, scale=scale)), ("model", estimator)]
        )
        scores = cross_validate(
            pipeline,
            x_train,
            y_train,
            cv=folds,
            scoring=scoring,
            error_score="raise",
            n_jobs=1,
        )
        comparison.append(
            {
                "model": name,
                **{
                    f"cv_{metric}": float(scores[f"test_{metric}"].mean())
                    * (-1 if scorer.startswith("neg_") else 1)
                    for metric, scorer in scoring.items()
                },
            }
        )
        pipelines[name] = pipeline
    comparison.sort(key=lambda item: item[selection], reverse=classification)
    selected = comparison[0]["model"]
    fitted = pipelines[selected].fit(x_train, y_train)
    predicted = fitted.predict(x_test)
    output = pd.DataFrame(
        {
            "record_number": df.index.get_indexer(x_test.index) + 1,
            "actual": [classes[i] for i in y_test] if classification else y_test,
            "predicted": [classes[i] for i in predicted]
            if classification
            else predicted,
        }
    )
    if classification:
        output["correct"] = y_test == predicted
        holdout = {
            "accuracy": float(accuracy_score(y_test, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, predicted)),
        }
        diagnostics = {
            "classes": classes,
            "confusion_matrix": confusion_matrix(
                y_test, predicted, labels=[0, 1]
            ).tolist(),
        }
    else:
        residual = y_test - predicted
        output["residual"] = residual
        holdout = {
            "mae": float(mean_absolute_error(y_test, predicted)),
            "rmse": float(math.sqrt(mean_squared_error(y_test, predicted))),
            "r2": float(r2_score(y_test, predicted)),
        }
        diagnostics = {
            "mean_residual": float(np.mean(residual)),
            "median_absolute_error": float(np.median(np.abs(residual))),
            "p90_absolute_error": float(np.percentile(np.abs(residual), 90)),
        }
    _add_source_positions(output, x_test.index, row_map)
    warnings = inspect_table(df, config.target if not classification else None)[
        "warnings"
    ]
    excluded = len(df) - len(usable)
    if classification and excluded:
        warnings.append(f"{excluded} 行缺少历史结果，未参与训练或评估。")
    summary = {
        "task": config.task,
        "target": config.target,
        "features": list(config.features),
        "split_mode": config.split_mode,
        "split_column": config.split_column,
        "train_rows": len(x_train),
        "holdout_rows": len(x_test),
        "excluded_missing_target_rows": excluded,
        "cv_folds": len(folds),
        "selection_metric": selection,
        "selected_model": selected,
        "candidate_comparison": comparison,
        "holdout": holdout,
        "diagnostics": diagnostics,
        "warnings": warnings,
    }
    return {"summary": summary, "predictions": output, "model": fitted}


def run_regression(
    df: pd.DataFrame, config: ExperimentConfig, row_map: pd.DataFrame | None = None
) -> dict:
    if config.task != "regression":
        raise ValueError("此运行入口仅支持数值回归。")
    return _run_supervised(df, config, row_map)


def _cluster_input(df: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
    x = df.loc[:, list(config.features)]
    if len(x) < 5:
        raise ValueError("相似分组至少需要 5 行记录。")
    if len(x.drop_duplicates()) < 2:
        raise ValueError("所选信息中不同的记录太少，请增加有区分度的列或记录。")
    return x


def _run_clustering(df: pd.DataFrame, config: ExperimentConfig, row_map) -> dict:
    _validate_config(df, config)
    x = _cluster_input(df, config)
    preprocessing = _preprocessor(x, scale=True)
    values = preprocessing.fit_transform(x)
    comparison, fitted = [], {}
    distinct = len(np.unique(values, axis=0))
    methods = TASK_METHODS["clustering"] if len(x) <= 2000 else ("K-means",)
    # Restrict parallel native libraries for the small local workload.
    with threadpool_limits(limits=1):
        for groups in range(2, min(4, distinct, len(x) - 1) + 1):
            for method in methods:
                model = (
                    KMeans(n_clusters=groups, n_init=10, random_state=config.random_state)
                    if method == "K-means"
                    else AgglomerativeClustering(n_clusters=groups)
                )
                labels = model.fit_predict(values)
                if len(np.unique(labels)) != groups:
                    continue
                score_indices = np.arange(len(values))
                if len(values) > 2000:
                    representatives = np.array(
                        [np.flatnonzero(labels == group)[0] for group in range(groups)]
                    )
                    remaining = np.setdiff1d(score_indices, representatives)
                    random_sample = np.random.default_rng(config.random_state).choice(
                        remaining, 2000 - groups, replace=False
                    )
                    score_indices = np.concatenate([representatives, random_sample])
                score = silhouette_score(values[score_indices], labels[score_indices])
                comparison.append({"model": method, "groups": groups, "silhouette": float(score)})
                fitted[method, groups] = model
    if not comparison:
        raise ValueError("处理后的记录差异太少，无法形成可比较的分组。")
    comparison.sort(key=lambda item: item["silhouette"], reverse=True)
    groups = comparison[0]["groups"]
    chosen = comparison[0]["model"]
    model = fitted[chosen, groups]
    output = x.copy()
    existing = set(x.columns) | {
        "record_id",
        "source_position",
        "source_row",
        "source_row_end",
        "sheet",
    }
    # Input headers may already use the export metadata names.
    original = []
    for name in output.columns:
        display = name
        while display in {
            "cluster",
            "record_number",
            "record_id",
            "source_position",
            "source_row",
            "source_row_end",
            "sheet",
        }:
            display = f"原表_{display}"
            while display in existing:
                display = f"原表_{display}"
            existing.add(display)
        original.append(display)
    output.columns = original
    output.insert(0, "cluster", model.labels_ + 1)
    output.insert(0, "record_number", np.arange(1, len(x) + 1))
    _add_source_positions(output, x.index, row_map)
    profiles = []
    for label in range(1, groups + 1):
        members = x.loc[model.labels_ == label - 1]
        profiles.append(
            {
                "cluster": label,
                "rows": len(members),
                "medians": {
                    col: float(members[col].median())
                    if members[col].notna().any()
                    else None
                    for col in x.columns
                },
            }
        )
    summary = {
        "task": "clustering",
        "target": None,
        "features": list(config.features),
        "selected_model": chosen,
        "selected_groups": groups,
        "selection_metric": "silhouette",
        "candidate_comparison": comparison,
        "rows": len(x),
        "score_sample_rows": min(2000, len(x)),
        "group_profiles": profiles,
        "warnings": [] if len(methods) > 1 else ["超过 2000 行，按计算预算跳过层次聚类。"],
    }
    return {
        "summary": summary,
        "predictions": output,
        "model": Pipeline([("preprocess", preprocessing), ("model", model)]),
    }


def run_experiment(
    df: pd.DataFrame, config: ExperimentConfig, row_map: pd.DataFrame | None = None
) -> dict:
    """Run a validated configuration from the page or a later advisor."""
    if config.task == "clustering":
        return _run_clustering(df, config, row_map)
    if config.task == "forecasting":
        series, frequency = prepare_series(df, config.split_column, config.target, config.horizon)
        result = run_forecast(series, frequency, config.horizon)
        result["summary"].update(
            task=config.task, target=config.target, features=[], split_mode="time",
            split_column=config.split_column,
        )
        if row_map is not None:
            ordered = pd.to_datetime(df[config.split_column], format="mixed", utc=True).sort_values().index
            _add_source_positions(result["predictions"], ordered[-config.horizon:], row_map)
        return result
    if config.task in {"regression", "classification"}:
        return _run_supervised(df, config, row_map)
    raise ValueError(f"任务 {config.task!r} 尚未实现。")


def validate_experiment(df: pd.DataFrame, config: ExperimentConfig) -> None:
    """Apply the same input and split requirements before the Run button."""
    if config.task == "forecasting":
        prepare_series(df, config.split_column, config.target, config.horizon)
        return
    _validate_config(df, config)
    if config.task == "clustering":
        _cluster_input(df, config)
    else:
        _supervised_data(df, config)


def feature_issue(series: pd.Series, *, clustering: bool) -> str | None:
    filled = series.dropna()
    if filled.nunique() < 2:
        return "可用取值没有变化"
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        if not np.isfinite(filled.to_numpy(dtype=float)).all():
            return "包含无穷值"
        return None
    if clustering:
        return "当前分组只使用数值列"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "日期列暂不直接参与建模"
    if filled.nunique() > 100:
        return "不同取值太多，可能是编号或自由文本"
    if any(len(str(value)) > 256 for value in filled.unique()):
        return "包含长文本"
    if filled.map(type).nunique() > 1:
        return "混用了不同类型的值"
    return None


def _validate_config(df: pd.DataFrame, config: ExperimentConfig) -> None:
    if config.task not in TASK_METHODS:
        raise ValueError("当前不支持该分析任务。")
    clustering = config.task == "clustering"
    if clustering and config.target is not None:
        raise ValueError("相似分组不使用历史结果列。")
    if not clustering:
        if config.target not in df:
            raise ValueError("历史结果列不在表格中。")
        target = df[config.target]
        if config.task == "regression" and (
            pd.api.types.is_bool_dtype(target)
            or not pd.api.types.is_numeric_dtype(target)
        ):
            raise ValueError("当前回归任务需要数值目标列。")
        if config.task == "classification" and target.nunique(dropna=True) != 2:
            raise ValueError("当前分类需要恰好两种历史结果，例如“是”和“否”。")
        if config.task == "classification" and (
            target.dropna().map(type).nunique() > 1
            or pd.api.types.is_datetime64_any_dtype(target)
        ):
            raise ValueError("请使用类型一致、非日期的类别结果列。")
        if (
            pd.api.types.is_numeric_dtype(target)
            and not np.isfinite(target.dropna().to_numpy(dtype=float)).all()
        ):
            raise ValueError("历史结果列包含无穷值，请先修正源表。")
    if len(config.features) < (2 if clustering else 1):
        raise ValueError(
            "相似分组至少需要两列不同的数值信息。"
            if clustering
            else "请至少选择一列可用的输入信息。"
        )
    if len(set(config.features)) != len(config.features):
        raise ValueError("输入列不可重复。")
    if config.missing_policy not in {"fill", "omit"}:
        raise ValueError("未知的缺失值处理方式。")
    for column in config.features:
        if column not in df or column in {config.target, config.split_column}:
            raise ValueError(f"列 {column!r} 不能作为本次输入。")
        problem = feature_issue(df[column], clustering=clustering)
        if problem:
            raise ValueError(f"列 {column!r} {problem}。")
        if config.missing_policy == "omit" and df[column].isna().any():
            raise ValueError(f"当前缺失处理方案不允许使用包含空值的列 {column!r}。")
    if clustering:
        return
    if config.split_mode not in {"random", "group", "time"}:
        raise ValueError("未知的数据划分方式。")
    if not 0 < config.test_size <= 0.5 or config.cv_folds < 3:
        raise ValueError("留出比例需在 0 到 0.5 之间，交叉验证至少 3 折。")
    if config.split_mode != "random" and (
        not config.split_column
        or config.split_column not in df
        or config.split_column == config.target
    ):
        raise ValueError("请选择一列可用的分组或时间信息。")


def _holdout_indices(
    df: pd.DataFrame, config: ExperimentConfig
) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(len(df))
    if config.split_mode == "random":
        stratify = None
        if config.task == "classification":
            stratify = pd.factorize(df[config.target])[0]
            if np.bincount(stratify).min() < config.cv_folds + 1:
                raise ValueError(
                    f"每类至少需要 {config.cv_folds + 1} 条历史记录，才能留出样本并进行分轮验证。"
                )
        return train_test_split(
            indices,
            test_size=config.test_size,
            random_state=config.random_state,
            stratify=stratify,
        )
    if config.split_mode == "group":
        groups = df[config.split_column]
        if groups.isna().any() or groups.nunique() <= config.cv_folds:
            raise ValueError(
                f"分组列不能有空值，且至少需要 {config.cv_folds + 1} 个不同组。"
            )
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=config.test_size, random_state=config.random_state
        )
        return next(splitter.split(df, groups=groups))
    timestamps = _timestamps(df[config.split_column])
    ordered = np.argsort(timestamps.to_numpy(), kind="stable")
    holdout_size = math.ceil(len(df) * config.test_size)
    train_idx, test_idx = ordered[:-holdout_size], ordered[-holdout_size:]
    if timestamps.iloc[train_idx].max() >= timestamps.iloc[test_idx].min():
        raise ValueError("同一时间点跨越训练和留出集边界，请调整时间列或整理样本。")
    return train_idx, test_idx


def _training_folds(train_df: pd.DataFrame, config: ExperimentConfig) -> list:
    classification = config.task == "classification"
    labels = pd.factorize(train_df[config.target])[0] if classification else None
    if config.split_mode == "random":
        splitter = (StratifiedKFold if classification else KFold)(
            n_splits=config.cv_folds, shuffle=True, random_state=config.random_state
        )
        if classification and (
            len(np.bincount(labels)) < 2 or np.bincount(labels).min() < config.cv_folds
        ):
            raise ValueError(
                f"训练部分至少需要每类各 {config.cv_folds} 行，才能分轮验证。"
            )
        return list(splitter.split(train_df, labels))
    if config.split_mode == "group":
        groups = train_df[config.split_column]
        if groups.nunique() < config.cv_folds:
            raise ValueError(f"训练集至少需要 {config.cv_folds} 个不同组用于交叉验证。")
        splitter = (StratifiedGroupKFold if classification else GroupKFold)(
            n_splits=config.cv_folds
        )
        return list(splitter.split(train_df, labels, groups=groups))
    folds = list(TimeSeriesSplit(n_splits=config.cv_folds).split(train_df))
    timestamps = _timestamps(train_df[config.split_column])
    if any(
        timestamps.iloc[train_idx].max() >= timestamps.iloc[test_idx].min()
        for train_idx, test_idx in folds
    ):
        raise ValueError("同一时间点跨越交叉验证折边界，请调整时间列或整理样本。")
    return folds


def _timestamps(values: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(values):
        raise ValueError("请选择日期或时间列，普通数字列不能直接作为日期。")
    timestamps = pd.to_datetime(values, errors="coerce", format="mixed", utc=True)
    if timestamps.isna().any():
        raise ValueError("时间列存在无法解析或为空的值。")
    return timestamps


def _category_text(frame: pd.DataFrame) -> pd.DataFrame:
    text = frame.astype("string").astype(object)
    return text.where(frame.notna(), np.nan)


def _preprocessor(x_train: pd.DataFrame, *, scale: bool) -> ColumnTransformer:
    numeric = x_train.select_dtypes(include="number").columns.tolist()
    categorical = x_train.select_dtypes(exclude="number").columns.tolist()
    transformers = []
    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(strategy="median", keep_empty_features=True),
                        ),
                        ("scale", StandardScaler() if scale else "passthrough"),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "text",
                            FunctionTransformer(
                                _category_text, feature_names_out="one-to-one"
                            ),
                        ),
                        (
                            "impute",
                            SimpleImputer(
                                strategy="most_frequent", keep_empty_features=True
                            ),
                        ),
                        (
                            "encode",
                            OneHotEncoder(handle_unknown="ignore"),
                        ),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(transformers, remainder="drop")
