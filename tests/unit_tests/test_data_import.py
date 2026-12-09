from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from simple_agent.data_import import ReadSettings, build_import, workbook_sheets
from simple_agent.tabular import ExperimentConfig, inspect_import, run_experiment

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def test_csv_preserves_layers_and_physical_source_ranges() -> None:
    data = (FIXTURES / "source_positions.csv").read_bytes()
    result = build_import(data, "source.csv")
    assert result["bytes"] == data
    assert result["read_df"]["code"].tolist() == ["001", "002", "003", ""]
    assert result["df"]["code"].tolist() == ["001", "002", "003"]
    assert result["df"]["note"].tolist() == ["NA", "two\nlines", "NULL"]
    assert result["row_map"]["source_row"].tolist() == [2, 4, 6, 7]
    assert result["row_map"]["source_row_end"].tolist() == [2, 5, 6, 7]
    assert result["cleanup"]["before"]["rows"] == 4
    assert result["cleanup"]["after"]["rows"] == 3
    assert result["cleanup"]["removed_empty_columns"] == ["empty"]
    assert result["cleanup"]["blank_cells"][0]["source_position"] == "CSV 6"
    assert result["cleanup"]["removed_row_positions"][0]["source_row"] == 7
    assert result["read_report"]["skipped_blank_lines"] == [
        {"source_row": 3, "source_row_end": 3}
    ]
    assert result["row_map"]["record_id"].is_unique
    assert "record_id" not in result["df"]


def test_explicit_missing_markers_change_version_but_not_original_values() -> None:
    data = (FIXTURES / "source_positions.csv").read_bytes()
    default = build_import(data, "source.csv")
    changed = build_import(
        data, "source.csv", ReadSettings(missing_markers=("NA", "NULL"))
    )
    assert default["file_id"] != changed["file_id"]
    pd.testing.assert_frame_equal(default["read_df"], changed["read_df"])
    assert len(changed["cleanup"]["marker_cells"]) == 2
    assert changed["df"]["note"].isna().sum() == 2


@pytest.mark.parametrize(
    "data,expected",
    [(b"value\n1\n2\n", 2), (b"word\nhello\nworld\n", 2), (b"value\n", 0)],
)
def test_single_column_text_and_header_only_are_readable(data, expected) -> None:
    result = build_import(data, "single.csv")
    assert len(result["read_df"]) == expected
    assert len(result["read_df"].columns) == 1
    assert inspect_import(result)["status"] == ("blocked" if not expected else "ready")


@pytest.mark.parametrize(
    "data", [b"x,y\n1,2,3\n", b"x,y\n1\n", b'x,y\n1,"unterminated\n']
)
def test_bad_record_shapes_are_not_skipped_or_used_as_index(data) -> None:
    with pytest.raises(ValueError, match="第 2"):
        build_import(data, "broken.csv")


def test_duplicate_and_blank_headers_require_visible_name_confirmation() -> None:
    data = b"name,name,\na,b,c\n"
    result = build_import(data, "headers.csv")
    assert result["needs_confirmation"]
    assert len(result["header_changes"]) == 2
    assert [field["field_id"] for field in result["fields"]] == ["c1", "c2", "c3"]
    confirmed = build_import(
        data, "headers.csv", ReadSettings(confirm_header_names=True)
    )
    assert not confirmed["needs_confirmation"]
    assert result["file_id"] == confirmed["file_id"]


def test_delimiter_encoding_header_and_text_options_are_reproducible() -> None:
    data = (FIXTURES / "semicolon.csv").read_bytes()
    single = build_import(data, "separator.csv")
    assert len(single["df"].columns) == 1
    assert any(
        item["kind"] == "delimiter_hint" for item in inspect_import(single)["issues"]
    )
    split = build_import(data, "separator.csv", ReadSettings(delimiter=";"))
    assert list(split["df"]) == ["code", "value"]
    assert split["file_id"] != single["file_id"]
    chinese = build_import((FIXTURES / "gb18030.csv").read_bytes(), "chinese.csv")
    assert chinese["resolved_settings"]["encoding"] == "gb18030"
    assert chinese["read_df"].iloc[0, 0] == "甲"
    text = build_import(
        "编号,值\n甲,1\n".encode("utf-16"), "utf16.csv", ReadSettings(encoding="utf-16")
    )
    assert text["read_df"].iloc[0, 0] == "甲"
    no_header = build_import(b"1,2\n3,4\n", "noheader.csv", ReadSettings(header_row=0))
    assert len(no_header["df"]) == 2
    shifted = build_import(
        b"description\nx,y\n1,2\n", "preamble.csv", ReadSettings(header_row=2)
    )
    assert shifted["row_map"].iloc[0]["source_row"] == 3
    numeric = build_import(b"id,value\n10,2\n20,3\n", "codes.csv")
    preserved = build_import(
        b"id,value\n10,2\n20,3\n", "codes.csv", ReadSettings(text_columns=("c1",))
    )
    assert preserved["df"]["id"].tolist() == ["10", "20"]
    assert numeric["file_id"] != preserved["file_id"]


def test_same_resolved_settings_keep_version_and_record_ids() -> None:
    data = b"x,y\n1,2\n3,4\n"
    automatic = build_import(data, "first.csv")
    explicit = build_import(data, "renamed.csv", ReadSettings(encoding="utf-8-sig"))
    assert automatic["file_id"] == explicit["file_id"]
    assert (
        automatic["row_map"]["record_id"].tolist()
        == explicit["row_map"]["record_id"].tolist()
    )


def test_excel_source_rows_booleans_dates_empty_sheet_and_failed_candidate() -> None:
    data = (FIXTURES / "workbook.xlsx").read_bytes()
    assert workbook_sheets(data, "source.xlsx") == ["观测", "空表", "重复表头", "公式"]
    settings = ReadSettings(sheet="观测", header_row=2)
    result = build_import(data, "source.xlsx", settings)
    assert result["df"].index.tolist() == [0, 2]
    assert result["row_map"].loc[2, "source_position"] == "观测!5"
    assert result["df"]["code"].tolist() == ["001", "002"]
    report = inspect_import(result)
    assert (
        next(row for row in report["field_profiles"] if row["字段"] == "flag")[
            "读取类型"
        ]
        == "布尔"
    )
    assert (
        next(row for row in report["field_profiles"] if row["字段"] == "date")[
            "读取类型"
        ]
        == "日期／时间"
    )
    empty = build_import(data, "source.xlsx", ReadSettings(sheet="空表"))
    assert inspect_import(empty)["status"] == "blocked"
    assert len(empty["read_df"].columns) == 2
    duplicate = build_import(data, "source.xlsx", ReadSettings(sheet="重复表头"))
    assert duplicate["needs_confirmation"]
    with pytest.raises(ValueError, match="公式"):
        build_import(data, "source.xlsx", ReadSettings(sheet="公式"))
    with pytest.raises(ValueError, match="工作表"):
        build_import(data, "source.xlsx", replace(settings, sheet="不存在"))
    assert result["sheet"] == "观测"


def test_actual_diabetes_csv_trains_with_physical_source_rows_after_blank_lines() -> (
    None
):
    original = (FIXTURES / "diabetes_observations.csv").read_text().splitlines()
    physical = original[:6] + [""] + original[6:]
    snapshot = build_import(("\n".join(physical) + "\n").encode(), "diabetes.csv")
    config = ExperimentConfig(
        "target", tuple(column for column in snapshot["df"] if column != "target")
    )
    result = run_experiment(snapshot["df"], config, snapshot["row_map"])
    assert len(result["summary"]["candidate_comparison"]) == 5
    for row in result["predictions"].itertuples():
        assert float(physical[row.source_row - 1].split(",")[-1]) == row.actual
        assert row.record_id in set(snapshot["row_map"]["record_id"])
    assert "source_position" in result["predictions"]


def test_equivalent_marker_policies_keep_version_and_preserve_blank_positions() -> None:
    data = b"x,y\n NA ,1\nnull,2\ntext,3\n"
    upper = build_import(
        data, "markers.csv", ReadSettings(missing_markers=("NA", "NULL"))
    )
    lower = build_import(
        data, "markers.csv", ReadSettings(missing_markers=("na", "null", "na"))
    )
    assert upper["file_id"] == lower["file_id"]
    assert upper["df"]["x"].isna().sum() == 2
    assert upper["read_df"].iloc[0, 0] == " NA "
    assert upper["cleanup"]["marker_cells"][0]["source_position"] == "CSV 2"
