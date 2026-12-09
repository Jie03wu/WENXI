from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from simple_agent.data_import import ReadSettings, build_import, workbook_sheets

from simple_agent.tabular import (
    ExperimentConfig,
    _holdout_indices,
    _validate_config,
    assess_import,
    experiment_key,
    run_regression,
)


def test_csv_and_excel_each_load_one_existing_table() -> None:
    df = pd.DataFrame({"index": [0.1, 0.2], "SPAD": [33.1, 35.2]})
    csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
    pd.testing.assert_frame_equal(build_import(csv_bytes, "measurements.csv")["df"], df)

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as workbook:
        df.to_excel(workbook, sheet_name="trial", index=False)
    assert workbook_sheets(output.getvalue(), "measurements.xlsx") == ["trial"]
    pd.testing.assert_frame_equal(
        build_import(
            output.getvalue(), "measurements.xlsx", ReadSettings(sheet="trial")
        )["df"],
        df,
    )


def test_real_comparison_and_preprocessing_use_training_rows_only() -> None:
    rng = np.random.default_rng(4)
    values = rng.normal(size=60)
    target = 30 + 4 * values + rng.normal(scale=0.5, size=60)
    df = pd.DataFrame(
        {
            "feature": values,
            "category": ["a", "b", "c"] * 20,
            "target": target,
        }
    )
    df.loc[2, "feature"] = np.nan
    df.loc[4, "category"] = None
    config = ExperimentConfig(target="target", features=("feature", "category"))

    result = run_regression(df, config)
    summary = result["summary"]
    assert {row["model"] for row in summary["candidate_comparison"]} == {
        "平均值基线", "岭回归", "随机森林", "极端随机树", "梯度提升树",
    }
    assert summary["selected_model"] == summary["candidate_comparison"][0]["model"]
    assert summary["train_rows"] + summary["holdout_rows"] == 60
    assert len(result["predictions"]) == summary["holdout_rows"]
    assert all(np.isfinite(value) for value in summary["holdout"].values())

    train_idx, _ = _holdout_indices(df, config)
    expected_median = df.iloc[train_idx]["feature"].median()
    learned_median = (
        result["model"]
        .named_steps["preprocess"]
        .named_transformers_["numeric"]
        .named_steps["impute"]
        .statistics_[0]
    )
    assert learned_median == pytest.approx(expected_median)


def test_group_and_time_splits_keep_holdout_separate() -> None:
    df = pd.DataFrame(
        {
            "group": np.repeat(list("ABCDEF"), 10),
            "date": pd.date_range("2024-01-01", periods=60),
            "feature": np.arange(60),
            "target": np.arange(60) * 2,
        }
    )
    group_config = ExperimentConfig(
        target="target", features=("feature",), split_mode="group", split_column="group"
    )
    train_idx, test_idx = _holdout_indices(df, group_config)
    assert set(df.iloc[train_idx]["group"]).isdisjoint(df.iloc[test_idx]["group"])

    time_config = ExperimentConfig(
        target="target", features=("feature",), split_mode="time", split_column="date"
    )
    train_idx, test_idx = _holdout_indices(
        df.sample(frac=1, random_state=9), time_config
    )
    shuffled = df.sample(frac=1, random_state=9)
    assert (
        shuffled.iloc[train_idx]["date"].max() < shuffled.iloc[test_idx]["date"].min()
    )


def test_time_split_rejects_equal_timestamps_at_holdout_boundary() -> None:
    df = pd.DataFrame(
        {
            "date": list(pd.date_range("2024-01-01", periods=47))
            + [pd.Timestamp("2024-02-16")] * 13,
            "feature": np.arange(60),
            "target": np.arange(60),
        }
    )
    config = ExperimentConfig(
        target="target", features=("feature",), split_mode="time", split_column="date"
    )
    with pytest.raises(ValueError, match="同一时间点"):
        _holdout_indices(df, config)


def test_experiment_key_changes_with_data_or_config() -> None:
    config = ExperimentConfig(target="SPAD", features=("index",))
    changed = ExperimentConfig(target="SPAD", features=("other",))
    assert experiment_key(b"first", config) != experiment_key(b"second", config)
    assert experiment_key(b"first", config) != experiment_key(b"first", changed)


def test_import_check_blocks_unusable_data_and_preserves_valid_rows() -> None:
    raw = pd.DataFrame(
        {
            "feature": list(range(30)) + [np.nan],
            "clean": list(range(30)) + [np.nan],
            "target": list(range(30)) + [np.nan],
            "empty": [np.nan] * 31,
        }
    )
    result = build_import(raw.to_csv(index=False).encode(), "blank.csv")
    prepared, cleanup = result["df"], result["cleanup"]
    assert {
        key: cleanup[key]
        for key in (
            "normalized_blank_cells",
            "removed_empty_rows",
            "removed_empty_columns",
        )
    } == {
        "normalized_blank_cells": 0,
        "removed_empty_rows": 1,
        "removed_empty_columns": ["empty"],
    }
    assert prepared.index[-1] == 29
    assert assess_import(prepared)["status"] == "ready"

    too_small = assess_import(prepared.head(29))
    assert too_small["status"] == "ready"
    assert not any("回归" in item["message"] for item in too_small["issues"])

    unusable = assess_import(prepared[["target"]])
    assert unusable["status"] == "ready"
    assert assess_import(prepared.iloc[:0])["status"] == "blocked"

    text_only = pd.DataFrame(
        {"feature": ["a"] * 40, "label": [f"row-{index}" for index in range(40)]}
    )
    assert assess_import(text_only)["status"] == "ready"

    invalid = prepared.copy()
    invalid.loc[0, "feature"] = np.inf
    assert assess_import(invalid)["nonfinite_by_column"] == {"feature": 1}
    assert assess_import(invalid)["status"] == "review"
    with pytest.raises(ValueError, match="含无穷值"):
        _validate_config(invalid, ExperimentConfig("target", ("feature",)))
    _validate_config(invalid, ExperimentConfig("target", ("clean",)))


def test_import_statistics_are_descriptive_not_automatic_outlier_deletion() -> None:
    df = pd.DataFrame({"feature": [1.0] * 39 + [100.0], "target": range(40)})
    quality = assess_import(df)
    feature_stats = next(
        row for row in quality["numeric_summary"] if row["列名"] == "feature"
    )
    assert quality["status"] == "ready"
    assert quality["rows"] == 40
    assert feature_stats["最大值"] == 100.0
    assert feature_stats["IQR 可疑值数"] == 1
    assert len(df) == 40


def test_import_treats_whitespace_only_cells_as_missing() -> None:
    df = pd.DataFrame({"feature": ["value", "  "], "target": [1.0, np.nan]})
    result = build_import(df.to_csv(index=False).encode(), "blank.csv")
    prepared, cleanup = result["df"], result["cleanup"]
    assert cleanup["normalized_blank_cells"] == 1
    assert cleanup["removed_empty_rows"] == 1
    assert len(prepared) == 1


def test_quality_findings_distinguish_constants_missing_values_and_tail_counts() -> (
    None
):
    df = pd.DataFrame(
        {
            "type": [2.0] * 39 + [np.nan],
            "feature": [1.0] * 39 + [100.0],
            "empty": [np.nan] * 40,
        }
    )
    original = df.copy(deep=True)
    report = assess_import(df)
    constant = next(item for item in report["issues"] if item["kind"] == "constant")
    assert constant["fields"] == ["type"]
    assert constant["details"] == [
        {"字段": "type", "唯一非空取值": "2.0", "非空记录数": 39, "空值数": 1}
    ]
    assert "一个或零个" not in constant["message"]
    empty = next(item for item in report["issues"] if item["kind"] == "empty_field")
    assert empty["fields"] == ["empty"]
    tails = next(item for item in report["issues"] if item["kind"] == "tails")
    assert tails["details"] == [{"字段": "feature", "尾部取值数": 1}]
    missing = next(item for item in report["issues"] if item["kind"] == "missing")
    assert missing["fields"] == ["type", "empty"]
    pd.testing.assert_frame_equal(df, original)
