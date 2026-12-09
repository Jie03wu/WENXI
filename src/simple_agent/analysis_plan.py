"""Reviewable rule-based recommendations shared by the UI and future advisors."""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from simple_agent.forecast import frequency_label, prepare_series
from simple_agent.tabular import (
    TASK_METHODS,
    ExperimentConfig,
    feature_issue,
    validate_experiment,
)


TASK_LABELS = {
    "regression": "回归 · 预测数值",
    "classification": "分类 · 判断类别",
    "clustering": "聚类 · 找相似分组",
    "forecasting": "时间序列预测",
}
SPLIT_LABELS = {"random": "随机划分", "group": "按对象分组", "time": "按时间先后"}
_LABEL_NAMES = {
    "target",
    "label",
    "class",
    "outcome",
    "result",
    "y",
    "目标",
    "标签",
    "结果",
}
_VALUE_WORDS = (
    "价格",
    "成交价",
    "成交金额",
    "挂牌价",
    "挂牌金额",
    "售价",
    "销量",
    "销售额",
    "产量",
    "price",
    "sales",
    "revenue",
)
_CLASS_WORDS = ("是否", "状态", "结局", "类别", "status", "outcome", "class")
_GROUP_NAMES = {
    "对象",
    "地块",
    "门店",
    "受试者",
    "设备",
    "批次",
    "subject",
    "patient",
    "batch",
    "store",
}


@dataclass(frozen=True)
class TaskContext:
    target_candidates: tuple[str, ...]
    suggested_target: str | None
    group_columns: tuple[str, ...]
    time_columns: tuple[str, ...]
    duplicate_rows: int

    @property
    def needs_split_choice(self) -> bool:
        return bool(self.group_columns or self.time_columns or self.duplicate_rows)


@dataclass(frozen=True)
class FeatureOptions:
    available: tuple[str, ...]
    recommended: tuple[str, ...]
    exclusions: dict[str, str]


@dataclass(frozen=True)
class AnalysisPlan:
    config: ExperimentConfig | None
    methods: tuple[str, ...]
    input_missing: dict[str, int]
    omitted_missing: tuple[str, ...]
    excluded_target_rows: int
    blockers: tuple[str, ...]
    frequency_label: str | None = None


def _normalized(column: str) -> str:
    return re.sub(r"[\s_-]", "", column.casefold())


def _looks_like_id(column: str) -> bool:
    tokens = re.split(r"[^a-z0-9]+", column.casefold())
    compact = _normalized(column)
    return (
        "id" in tokens
        or compact
        in {
            "编号",
            "序号",
            "代码",
            "样本号",
            "房屋号",
            "id",
            "rowid",
            "recordid",
            "sampleid",
            "houseid",
        }
        or column.endswith(("编号", "序号", "ID", "Id"))
    )


def _is_date(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    samples = series.dropna().head(30)
    if samples.empty or not samples.map(lambda value: isinstance(value, str)).all():
        return False
    return bool(
        samples.str.match(r"^\d{4}[-/]\d{1,2}([-/]\d{1,2})?(\b|T)").all()
        and pd.to_datetime(samples, errors="coerce", format="mixed", utc=True)
        .notna()
        .all()
    )


def _looks_like_outcome(column: str) -> bool:
    name = _normalized(column)
    return name in _LABEL_NAMES or any(
        word in name
        for word in (*_VALUE_WORDS, *_CLASS_WORDS, "事后", "最终", "actual")
    )


def _matches_task(series: pd.Series, task: str) -> bool:
    if task == "classification":
        values = series.dropna()
        return (
            not _is_date(series)
            and values.nunique() == 2
            and values.map(type).nunique() == 1
            and (
                not pd.api.types.is_numeric_dtype(series)
                or values.abs().lt(float("inf")).all()
            )
        )
    return (
        pd.api.types.is_numeric_dtype(series)
        and not pd.api.types.is_bool_dtype(series)
        and (series.nunique() > 1 or (task == "forecasting" and series.notna().any()))
        and series.dropna().abs().lt(float("inf")).all()
    )


def inspect_task(df: pd.DataFrame, task: str) -> TaskContext:
    """Return suggestions and evidence without choosing the business intent."""
    targets = ()
    if task != "clustering":
        targets = tuple(
            column
            for column in df
            if not _looks_like_id(column) and _matches_task(df[column], task)
        )
    semantic = tuple(column for column in targets if _looks_like_outcome(column))
    return TaskContext(
        targets,
        semantic[0] if len(semantic) == 1 else None,
        tuple(
            column
            for column in df
            if (_looks_like_id(column) or _normalized(column) in _GROUP_NAMES)
            and 1 < df[column].nunique() < df[column].count()
        ),
        tuple(column for column in df if _is_date(df[column])),
        int(df.duplicated().sum()),
    )


def recommend_features(
    df: pd.DataFrame, task: str, target: str | None, split_column: str | None
) -> FeatureOptions:
    available, recommended, exclusions = [], [], {}
    for column in df:
        if column == target:
            exclusions[column] = "作为历史答案使用"
        elif column == split_column:
            exclusions[column] = "仅用于划分记录"
        elif _looks_like_id(column):
            exclusions[column] = "疑似标识列，默认只用于回查或划分"
        elif _is_date(df[column]):
            exclusions[column] = "时间列暂不直接参与计算"
        elif problem := feature_issue(df[column], clustering=task == "clustering"):
            exclusions[column] = problem
        else:
            available.append(column)
            if _looks_like_outcome(column):
                exclusions[column] = "可能是结果列，确认用途后可手动加入"
            else:
                recommended.append(column)
    return FeatureOptions(tuple(available), tuple(recommended), exclusions)


def build_analysis_plan(
    df: pd.DataFrame,
    *,
    task: str,
    target: str | None,
    features: tuple[str, ...],
    split_mode: str | None,
    split_column: str | None,
    missing_policy: str,
) -> AnalysisPlan:
    """Validate explicit choices. A future advisor's choices go through this path."""
    methods = TASK_METHODS[task]
    omitted = tuple(
        column
        for column in features
        if column in df and missing_policy == "omit" and df[column].isna().any()
    )
    used = tuple(column for column in features if column not in omitted)
    usable = df.dropna(subset=[target]) if target in df else df
    input_missing = {
        column: int(usable[column].isna().sum())
        for column in used
        if column in df and usable[column].isna().any()
    }
    excluded_target_rows = len(df) - len(usable)
    config = ExperimentConfig(
        target=target,
        features=used,
        task=task,
        split_mode=split_mode or "random",
        split_column=split_column,
        missing_policy=missing_policy,
    )
    blockers = ()
    if task != "clustering" and target is None:
        blockers = ("请先确认表中记录历史结果的那一列。",)
    elif task != "clustering" and split_mode is None:
        blockers = ("请先确认怎样划分训练和验证记录。",)
    else:
        try:
            validate_experiment(df, config)
        except (ValueError, TypeError) as error:
            blockers = (str(error),)
    return AnalysisPlan(
        None if blockers else config,
        methods,
        input_missing,
        omitted,
        excluded_target_rows,
        blockers,
    )


def build_forecast_plan(
    df: pd.DataFrame, target: str | None, time_column: str | None, horizon: int
) -> AnalysisPlan:
    config = ExperimentConfig(
        target=target, features=(), task="forecasting", split_mode="time",
        split_column=time_column, horizon=horizon,
    )
    blockers = ()
    period = None
    try:
        _, frequency = prepare_series(df, time_column, target, horizon)
        period = frequency_label(frequency)
    except (ValueError, TypeError) as error:
        blockers = (str(error),)
    return AnalysisPlan(
        None if blockers else config, TASK_METHODS["forecasting"], {}, (), 0, blockers,
        frequency_label=period,
    )
