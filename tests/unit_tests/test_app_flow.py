"""Browser workflows and import state contracts without a model API key."""

import io
from pathlib import Path

import pandas as pd
import pytest
from sklearn.datasets import load_diabetes
from streamlit.testing.v1 import AppTest


def start_workspace(app: AppTest) -> AppTest:
    next(button for button in app.button if "立即开始" in button.label).click().run()
    assert app.session_state["view"] == "data"
    return app


def choose_task(app: AppTest, task: str) -> None:
    next(radio for radio in app.radio if radio.label == "分析任务").set_value(task).run(
        timeout=30
    )


def start_analysis(app: AppTest) -> None:
    next(
        button for button in app.button if button.label.startswith("开始分析")
    ).click().run(timeout=30)


def test_one_uploaded_table_reaches_real_holdout_metrics() -> None:
    project_root = Path(__file__).resolve().parents[2]
    app = start_workspace(
        AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()
    )
    data = load_diabetes(as_frame=True).frame.to_csv(index=False).encode("utf-8")
    app.file_uploader[0].upload("diabetes.csv", data, "text/csv").run()
    assert not app.file_uploader
    app.get("segmented_control")[0].set_value("描述性统计与分析").run()
    assert not next(
        button for button in app.button if "取值频数" in button.label
    ).disabled
    next(
        button for button in app.button if button.label.startswith("下一步")
    ).click().run()
    assert app.session_state["view"] == "config"
    choose_task(app, "regression")
    assert app.selectbox[0].value == "target"
    start_analysis(app)

    assert not app.exception
    assert not app.error
    assert app.session_state["view"] == "compare"
    assert next(
        button for button in app.button if button.key == "step-diagnose"
    ).disabled
    assert next(
        button for button in app.button if button.key == "step-analysis"
    ).disabled
    assert {metric.label for metric in app.metric} == {
        "测试集 MAE",
        "测试集 RMSE",
        "测试集 R²",
    }
    assert not app.get("download_button")
    next(
        button for button in app.button if button.label.startswith("下一步")
    ).click().run()
    assert app.session_state["view"] == "diagnose"
    assert not next(
        button for button in app.button if button.key == "step-compare"
    ).disabled
    assert next(
        button for button in app.button if button.key == "step-analysis"
    ).disabled
    next(
        button for button in app.button if button.label.startswith("下一步")
    ).click().run()
    assert app.session_state["view"] == "analysis"
    assert len(app.get("download_button")) == 2

    next(button for button in app.button if button.key == "step-config").click().run()
    app.multiselect[0].set_value(["age"]).run()
    assert not app.metric
    assert not app.get("download_button")
    assert app.session_state.get("experiment") is None
    assert all(
        button.disabled
        for button in app.button
        if button.key in {"step-compare", "step-diagnose", "step-analysis"}
    )


def test_replacing_the_single_active_table_requires_confirmation() -> None:
    project_root = Path(__file__).resolve().parents[2]
    app = start_workspace(
        AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()
    )
    data = load_diabetes(as_frame=True).frame.to_csv(index=False).encode("utf-8")
    app.file_uploader[0].upload("first.csv", data, "text/csv").run()

    next(button for button in app.button if button.label == "更换表格").click().run()
    assert app.session_state["active_upload"]["name"] == "first.csv"
    assert len(app.file_uploader) == 1

    app.file_uploader[0].upload("second.csv", data, "text/csv").run()
    assert app.session_state["active_upload"]["name"] == "first.csv"
    next(button for button in app.button if button.label == "确认替换").click().run()
    assert not app.exception
    assert app.session_state["active_upload"]["name"] == "second.csv"
    assert not app.file_uploader
    assert not app.metric


def test_invalid_regression_target_stops_before_model_configuration() -> None:
    project_root = Path(__file__).resolve().parents[2]
    app = start_workspace(
        AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()
    )
    table = pd.DataFrame({"feature": range(40), "target": ["class-a", "class-b"] * 20})
    app.file_uploader[0].upload(
        "classes.csv", table.to_csv(index=False).encode("utf-8"), "text/csv"
    ).run()
    next(
        button for button in app.button if button.label.startswith("下一步")
    ).click().run()
    choose_task(app, "regression")
    assert "target" not in app.selectbox[0].options
    assert next(
        button for button in app.button if button.label.startswith("开始分析")
    ).disabled


def test_import_check_is_not_tied_to_the_current_regression_task() -> None:
    project_root = Path(__file__).resolve().parents[2]
    app = start_workspace(
        AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()
    )
    table = pd.DataFrame({"feature": ["a"] * 40, "label": ["yes", "no"] * 20})
    app.file_uploader[0].upload(
        "labels.csv", table.to_csv(index=False).encode("utf-8"), "text/csv"
    ).run()
    assert not app.exception
    assert app.session_state["data_section"] == "数据概况与质量"
    assert "读取类型" in app.dataframe[0].value.columns
    app.get("segmented_control")[0].set_value("描述性统计与分析").run()
    assert not app.exception
    assert app.session_state["data_section"] == "描述性统计与分析"
    assert next(button for button in app.button if "数值分布" in button.label).disabled
    next(button for button in app.button if "取值频数" in button.label).click().run()
    assert not app.exception
    next(button for button in app.button if "统计明细" in button.label).click().run()
    assert len(app.get("dataframe")) > 0
    app.get("segmented_control")[0].set_value("数据预览").run()
    assert app.session_state["data_section"] == "数据预览"
    assert len(app.get("dataframe")) == 1
    assert not next(
        button for button in app.button if button.label.startswith("下一步")
    ).disabled
    next(
        button for button in app.button if button.label.startswith("下一步")
    ).click().run()
    assert app.session_state["view"] == "config"
    assert not app.selectbox
    assert app.radio[0].label == "分析任务"
    choose_task(app, "classification")
    assert app.selectbox[0].value == "label"


def test_invalid_replacement_keeps_current_table() -> None:
    project_root = Path(__file__).resolve().parents[2]
    app = start_workspace(
        AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()
    )
    data = load_diabetes(as_frame=True).frame.to_csv(index=False).encode("utf-8")
    app.file_uploader[0].upload("first.csv", data, "text/csv").run()
    next(button for button in app.button if button.label == "更换表格").click().run()
    app.file_uploader[0].upload(
        "invalid.csv", b"first,second\n1,2,3\n", "text/csv"
    ).run()
    assert app.session_state["active_upload"]["name"] == "first.csv"
    assert any("读取未完成" in item.value for item in app.error)
    assert next(button for button in app.button if button.label == "确认替换").disabled


def test_table_with_only_blank_values_cannot_open_empty_analysis_charts() -> None:
    project_root = Path(__file__).resolve().parents[2]
    app = start_workspace(
        AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()
    )
    app.file_uploader[0].upload(
        "blank.csv", b"first,second\n , \n , \n", "text/csv"
    ).run()
    assert app.session_state["data_section"] == "数据概况与质量"
    assert next(
        button for button in app.button if button.label.startswith("下一步")
    ).disabled
    app.get("segmented_control")[0].set_value("描述性统计与分析").run()
    assert not app.exception
    assert not [button for button in app.button if "数值分布" in button.label]
    assert any("没有足够的记录或字段" in item.value for item in app.info)


def test_finish_analysis_returns_home_with_a_fresh_workflow(monkeypatch) -> None:
    monkeypatch.setenv("SILICONFLOW_API_KEY", "")
    project_root = Path(__file__).resolve().parents[2]
    app = start_workspace(
        AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()
    )
    data = load_diabetes(as_frame=True).frame.to_csv(index=False).encode("utf-8")
    app.file_uploader[0].upload("diabetes.csv", data, "text/csv").run()
    next(
        button for button in app.button if button.label.startswith("下一步")
    ).click().run()
    choose_task(app, "regression")
    start_analysis(app)
    for _ in range(2):
        next(
            button for button in app.button if button.label.startswith("下一步")
        ).click().run()
    assert app.session_state["view"] == "analysis"
    assert next(b for b in app.button if b.label == "生成完整 AI 分析").disabled
    assert len(app.get("download_button")) == 2

    next(button for button in app.button if button.label == "返回首页").click().run()
    assert app.session_state["view"] == "home"
    assert app.session_state.get("active_upload") is not None
    next(
        button for button in app.button if "继续当前分析" in button.label
    ).click().run()
    assert app.session_state["view"] == "analysis"

    next(b for b in app.button if b.key == "finish-analysis-bottom").click().run()
    assert not app.exception
    assert app.session_state["view"] == "home"
    for key in (
        "active_upload",
        "config_draft",
        "experiment",
        "experiment_key",
        "analysis",
        "last_work_view",
        "confirmed_dataset_id",
        "result_steps",
    ):
        assert app.session_state.get(key) is None
    next(
        button for button in app.button if "立即开始使用" in button.label
    ).click().run()
    assert app.session_state["view"] == "data"
    assert len(app.file_uploader) == 1


def test_quality_evidence_opens_exact_field_without_changing_data_or_experiment() -> (
    None
):
    root = Path(__file__).resolve().parents[2]
    app = start_workspace(
        AppTest.from_file(str(root / "app.py"), default_timeout=60).run()
    )
    table = pd.DataFrame(
        {"feature": [1.0] * 39 + [100.0], "type": [7] * 40, "text": ["a"] * 40}
    )
    data = table.to_csv(index=False).encode()
    app.file_uploader[0].upload("observations.csv", data, "text/csv").run()
    file_id = app.session_state["active_upload"]["bytes"]
    app.session_state["experiment"] = {"sentinel": "preserved"}
    app.session_state["analysis"] = "existing interpretation"
    # Constants share one finding; the second button belongs to the tail finding.
    buttons = [button for button in app.button if button.label == "查看该字段分布  ↗"]
    buttons[-1].click().run()
    assert not app.exception
    assert app.session_state["data_section"] == "描述性统计与分析"
    assert (
        next(box for box in app.selectbox if box.label == "选择数值字段").value
        == "feature"
    )
    assert any("直方图" in item.value for item in app.markdown)
    assert any("箱线图" in item.value for item in app.markdown)
    assert app.session_state["experiment"] == {"sentinel": "preserved"}
    assert app.session_state["analysis"] == "existing interpretation"
    assert app.session_state["active_upload"]["bytes"] == file_id == data
    app.get("segmented_control")[0].set_value("数据概况与质量").run()
    next(box for box in app.selectbox if box.label == "查看哪个字段？").set_value(
        "text"
    ).run()
    [button for button in app.button if button.label == "查看该字段分布  ↗"][
        0
    ].click().run()
    assert not app.exception
    assert (
        next(box for box in app.selectbox if box.label == "选择频数字段").value
        == "text"
    )
    app.get("segmented_control")[0].set_value("数据预览").run()
    pd.testing.assert_frame_equal(app.dataframe[0].value, table.head(20))
    next(box for box in app.checkbox if box.label == "显示源文件位置").set_value(
        True
    ).run()
    pd.testing.assert_frame_equal(
        app.dataframe[0].value.drop(columns="来源位置"), table.head(20)
    )


def test_missing_finding_opens_missing_overview_and_preserves_experiment() -> None:
    root = Path(__file__).resolve().parents[2]
    app = start_workspace(
        AppTest.from_file(str(root / "app.py"), default_timeout=60).run()
    )
    table = pd.DataFrame({"feature": range(40), "target": range(40)})
    table.loc[:2, "feature"] = float("nan")
    data = table.to_csv(index=False).encode()
    app.file_uploader[0].upload("missing.csv", data, "text/csv").run()
    app.session_state["experiment"] = {"sentinel": "preserved"}
    next(
        button for button in app.button if button.label == "查看缺失分布  ↗"
    ).click().run()
    assert not app.exception
    assert app.session_state["data_section"] == "描述性统计与分析"
    assert any(item.value == "缺失分布" for item in app.subheader)
    assert any("字段缺失率" in item.value for item in app.markdown)
    assert app.session_state["active_upload"]["bytes"] == data
    assert app.session_state["experiment"] == {"sentinel": "preserved"}


def test_read_settings_preview_cancel_and_commit_use_data_versions() -> None:
    root = Path(__file__).resolve().parents[2]
    app = start_workspace(
        AppTest.from_file(str(root / "app.py"), default_timeout=60).run()
    )
    data = b"code,value\n10,1\n20,2\n"
    app.file_uploader[0].upload("codes.csv", data, "text/csv").run()
    version = app.session_state["import_context"]["file_id"]
    app.session_state["experiment"] = {"sentinel": "preserved"}
    next(
        button for button in app.button if button.label == "调整读取方式"
    ).click().run()
    next(
        button for button in app.button if button.label == "应用读取设置"
    ).click().run()
    assert not app.exception
    assert app.session_state["experiment"] == {"sentinel": "preserved"}
    assert app.session_state["import_context"]["file_id"] == version
    next(
        button for button in app.button if button.label == "调整读取方式"
    ).click().run()
    next(
        widget for widget in app.multiselect if widget.label.startswith("按文本读取")
    ).set_value(["c1"]).run()
    assert app.session_state["import_context"]["df"]["code"].tolist() == [10, 20]
    assert app.session_state["experiment"] == {"sentinel": "preserved"}
    next(button for button in app.button if button.label == "取消调整").click().run()
    assert app.session_state["import_context"]["file_id"] == version
    next(
        button for button in app.button if button.label == "调整读取方式"
    ).click().run()
    next(
        widget for widget in app.multiselect if widget.label.startswith("按文本读取")
    ).set_value(["c1"]).run()
    next(
        button for button in app.button if button.label == "应用读取设置"
    ).click().run()
    assert not app.exception
    assert app.session_state["import_context"]["df"]["code"].tolist() == ["10", "20"]
    assert app.session_state["import_context"]["file_id"] != version
    assert app.session_state.get("experiment") is None


def test_excel_header_adjustment_and_failed_sheet_change_preserve_current_data() -> (
    None
):
    root = Path(__file__).resolve().parents[2]
    app = start_workspace(
        AppTest.from_file(str(root / "app.py"), default_timeout=60).run()
    )
    app.file_uploader[0].upload(
        "source.xlsx",
        (root / "tests/fixtures/workbook.xlsx").read_bytes(),
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ).run()
    assert not app.exception
    assert app.session_state.get("active_upload") is None
    next(widget for widget in app.radio if widget.label == "表头读取方式").set_value(
        "指定表头所在行"
    ).run()
    app.number_input[0].set_value(2).run()
    next(button for button in app.button if button.label == "确认读取").click().run()
    assert not app.exception
    context = app.session_state["import_context"]
    assert context["sheet"] == "观测"
    assert context["row_map"].loc[2, "source_position"] == "观测!5"
    version = context["file_id"]
    app.session_state["experiment"] = {"sentinel": "preserved"}
    next(
        button for button in app.button if button.label == "调整读取方式"
    ).click().run()
    next(
        widget for widget in app.selectbox if widget.label == "Excel 工作表"
    ).set_value("公式").run()
    assert any("公式" in error.value for error in app.error)
    assert next(
        button for button in app.button if button.label == "应用读取设置"
    ).disabled
    assert app.session_state["import_context"]["file_id"] == version
    assert app.session_state["experiment"] == {"sentinel": "preserved"}
    next(button for button in app.button if button.label == "取消调整").click().run()
    assert app.session_state["active_upload"]["sheet"] == "观测"
    assert app.session_state["experiment"] == {"sentinel": "preserved"}


def test_single_text_column_explores_before_regression_checks() -> None:
    root = Path(__file__).resolve().parents[2]
    app = start_workspace(
        AppTest.from_file(str(root / "app.py"), default_timeout=60).run()
    )
    app.file_uploader[0].upload("words.csv", b"word\nhello\nworld\n", "text/csv").run()
    assert app.session_state["data_ready"]
    app.get("segmented_control")[0].set_value("描述性统计与分析").run()
    assert next(button for button in app.button if "数值分布" in button.label).disabled
    assert not next(
        button for button in app.button if "取值频数" in button.label
    ).disabled
    next(button for button in app.button if "取值频数" in button.label).click().run()
    assert not app.exception
    next(
        button for button in app.button if button.label.startswith("下一步")
    ).click().run()
    assert app.session_state["view"] == "config"
    choose_task(app, "regression")
    assert any("需要数值目标列" in item.value for item in app.info)


def test_frequency_keeps_actual_missing_and_literal_missing_label_separate() -> None:
    root = Path(__file__).resolve().parents[2]
    app = start_workspace(
        AppTest.from_file(str(root / "app.py"), default_timeout=60).run()
    )
    data = "text,value\n（空值）,1\n,2\na,3\n".encode()
    app.file_uploader[0].upload("labels.csv", data, "text/csv").run()
    app.get("segmented_control")[0].set_value("描述性统计与分析").run()
    next(button for button in app.button if "取值频数" in button.label).click().run()
    frequency = app.dataframe[0].value
    assert set(frequency["取值"]) == {"（空值）", "〈缺失单元格〉", "a"}
    assert frequency["记录数"].tolist() == [1, 1, 1]


def test_duplicate_header_requires_confirmation_before_accepting_data() -> None:
    root = Path(__file__).resolve().parents[2]
    app = start_workspace(
        AppTest.from_file(str(root / "app.py"), default_timeout=60).run()
    )
    app.file_uploader[0].upload("headers.csv", b"name,name\na,b\n", "text/csv").run()
    assert app.session_state.get("active_upload") is None
    assert next(button for button in app.button if button.label == "确认读取").disabled
    next(box for box in app.checkbox if box.label == "确认使用以上字段名称").set_value(
        True
    ).run()
    next(button for button in app.button if button.label == "确认读取").click().run()
    assert not app.exception
    assert app.session_state["import_context"]["header_changes"][0]["原表头"] == "name"
    assert app.session_state["import_context"]["df"].columns.is_unique


def test_leading_zero_evidence_excludes_empty_record() -> None:
    root = Path(__file__).resolve().parents[2]
    app = start_workspace(
        AppTest.from_file(str(root / "app.py"), default_timeout=60).run()
    )
    app.file_uploader[0].upload(
        "source.csv",
        (root / "tests/fixtures/source_positions.csv").read_bytes(),
        "text/csv",
    ).run()
    assert not app.exception
    assert any(
        item.label == "查看相关记录与源位置 · 3 行，最多展示 20 行"
        for item in app.expander
    )


def test_reading_and_exploring_do_not_confirm_or_unlock_the_next_step() -> None:
    root = Path(__file__).resolve().parents[2]
    app = start_workspace(AppTest.from_file(str(root / "app.py")).run())
    app.file_uploader[0].upload("notes.csv", b"note\nfirst\nsecond\n", "text/csv").run()
    assert app.session_state["data_ready"]
    assert app.session_state.get("confirmed_dataset_id") is None
    assert next(button for button in app.button if button.key == "step-config").disabled
    for section in ("描述性统计与分析", "数据预览", "数据概况与质量"):
        app.get("segmented_control")[0].set_value(section).run()
        assert next(
            button for button in app.button if button.key == "step-config"
        ).disabled
    # The page entry also checks permission, rather than trusting disabled buttons.
    app.session_state["view"] = "config"
    app.run()
    assert app.session_state["view"] == "data"
    assert not app.exception
    next(
        button for button in app.button if button.label.startswith("下一步")
    ).click().run()
    version = app.session_state["import_context"]["file_id"]
    assert app.session_state["confirmed_dataset_id"] == version
    assert app.session_state["view"] == "config"
    next(button for button in app.button if button.key == "step-data").click().run()
    assert not next(
        button for button in app.button if button.key == "step-config"
    ).disabled
    assert app.session_state["confirmed_dataset_id"] == version


def test_pending_read_settings_pause_navigation_and_only_changed_data_relocks() -> None:
    root = Path(__file__).resolve().parents[2]
    app = start_workspace(AppTest.from_file(str(root / "app.py")).run())
    data = b"code,value\n10,1\n20,2\n"
    app.file_uploader[0].upload("codes.csv", data, "text/csv").run()
    next(
        button for button in app.button if button.label.startswith("下一步")
    ).click().run()
    next(button for button in app.button if button.key == "step-data").click().run()
    version = app.session_state["confirmed_dataset_id"]
    next(
        button for button in app.button if button.label == "调整读取方式"
    ).click().run()
    assert next(
        button for button in app.button if button.label.startswith("下一步")
    ).disabled
    assert next(button for button in app.button if button.key == "step-config").disabled
    next(button for button in app.button if button.label == "取消调整").click().run()
    assert app.session_state["confirmed_dataset_id"] == version
    assert not next(
        button for button in app.button if button.key == "step-config"
    ).disabled
    next(
        button for button in app.button if button.label == "调整读取方式"
    ).click().run()
    next(
        button for button in app.button if button.label == "应用读取设置"
    ).click().run()
    assert app.session_state["confirmed_dataset_id"] == version
    next(
        button for button in app.button if button.label == "调整读取方式"
    ).click().run()
    next(
        widget for widget in app.multiselect if widget.label.startswith("按文本读取")
    ).set_value(["c1"]).run()
    next(
        button for button in app.button if button.label == "应用读取设置"
    ).click().run()
    assert app.session_state["import_context"]["file_id"] != version
    assert app.session_state.get("confirmed_dataset_id") is None
    assert next(button for button in app.button if button.key == "step-config").disabled
    assert app.session_state["view"] == "data"


def test_excel_multiple_sheets_are_chosen_before_accepting_a_table() -> None:
    root = Path(__file__).resolve().parents[2]
    app = start_workspace(AppTest.from_file(str(root / "app.py")).run())
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as workbook:
        pd.DataFrame({"value": [1, 2]}).to_excel(
            workbook, sheet_name="一月", index=False
        )
        pd.DataFrame({"value": [3, 4]}).to_excel(
            workbook, sheet_name="二月", index=False
        )
    app.file_uploader[0].upload(
        "months.xlsx",
        output.getvalue(),
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ).run()
    assert app.session_state.get("active_upload") is None
    assert next(button for button in app.button if button.key == "step-config").disabled
    next(
        widget for widget in app.selectbox if widget.label == "Excel 工作表"
    ).set_value("二月").run()
    next(button for button in app.button if button.label == "确认读取").click().run()
    assert not app.exception
    assert app.session_state["import_context"]["sheet"] == "二月"
    assert app.session_state["import_context"]["df"]["value"].tolist() == [3, 4]
    assert next(button for button in app.button if button.key == "step-config").disabled


def test_data_replacement_invalidates_confirmation_and_all_result_access() -> None:
    root = Path(__file__).resolve().parents[2]
    app = start_workspace(AppTest.from_file(str(root / "app.py")).run())
    app.file_uploader[0].upload("first.csv", b"note\nfirst\n", "text/csv").run()
    next(
        button for button in app.button if button.label.startswith("下一步")
    ).click().run()
    next(button for button in app.button if button.key == "step-data").click().run()
    # Stand-ins let this navigation check avoid retraining a model.
    app.session_state["experiment"] = {"sentinel": "old result"}
    app.session_state["result_steps"] = ("compare", "diagnose", "analysis")
    next(button for button in app.button if button.label == "更换表格").click().run()
    app.file_uploader[0].upload("next.csv", b"note\nsecond\n", "text/csv").run()
    assert app.session_state.get("confirmed_dataset_id") is not None
    next(button for button in app.button if button.label == "确认替换").click().run()
    assert app.session_state.get("confirmed_dataset_id") is None
    assert app.session_state.get("experiment") is None
    assert app.session_state.get("result_steps") is None
    assert all(
        button.disabled
        for button in app.button
        if button.key
        in {"step-config", "step-compare", "step-diagnose", "step-analysis"}
    )
    app.session_state["view"] = "analysis"
    app.run()
    assert app.session_state["view"] == "data"
    assert not app.get("download_button")
    assert not app.exception


@pytest.mark.parametrize("task", ["classification", "clustering"])
def test_quick_tasks_reach_real_results_and_export(task: str) -> None:
    root = Path(__file__).resolve().parents[2]
    app = start_workspace(
        AppTest.from_file(str(root / "app.py"), default_timeout=60).run()
    )
    frame = pd.DataFrame(
        {
            "房屋编号": [f"H-{index:03d}" for index in range(60)],
            "面积": [60 + i + (60 if i % 2 else 0) for i in range(60)],
            "房龄": [i % 17 + 1 for i in range(60)],
            "地铁距离": [None if i % 10 == 0 else i * 50 for i in range(60)],
            "成交价": [300 + i * 3 for i in range(60)],
            "是否在30天内售出": ["是" if i % 2 else "否" for i in range(60)],
        }
    )
    app.file_uploader[0].upload(
        "houses.csv", frame.to_csv(index=False).encode(), "text/csv"
    ).run()
    next(b for b in app.button if b.label.startswith("下一步")).click().run()
    choose_task(app, task)
    assert not app.exception
    assert not next(b for b in app.button if b.label.startswith("开始分析")).disabled
    if task == "clustering":
        assert not any(box.label == "要预测表中的哪项结果？" for box in app.selectbox)
    else:
        assert app.selectbox[0].value == "是否在30天内售出"
    start_analysis(app)
    assert not app.exception
    assert not app.error
    assert app.session_state["view"] == "compare"
    result = app.session_state["experiment"]
    summary, predictions = result["summary"], result["predictions"]
    assert summary["task"] == task
    assert summary["features"] == ["面积", "房龄", "地铁距离"]
    assert summary["preprocessing"]["input_missing"] == {"地铁距离": 6}
    assert predictions["source_position"].notna().all()
    if task == "classification":
        assert len(predictions) == 12
        assert set(predictions["actual"]) == {"是", "否"}
        assert {row["model"] for row in summary["candidate_comparison"]} == {
            "多数类基线", "逻辑回归", "随机森林", "梯度提升树",
        }
    else:
        assert len(predictions) == len(frame)
        assert predictions["cluster"].nunique() == summary["selected_groups"]
        assert sum(group["rows"] for group in summary["group_profiles"]) == len(frame)
    for _ in range(2):
        next(b for b in app.button if b.label.startswith("下一步")).click().run()
        assert not app.exception
    assert app.session_state["view"] == "analysis"
    assert len(app.get("download_button")) == 2
    next(b for b in app.button if b.key == "step-config").click().run()
    choose_task(app, "regression")
    assert app.session_state.get("experiment") is None
    assert next(b for b in app.button if b.key == "step-analysis").disabled


def test_quick_plan_asks_when_target_or_record_relationship_is_ambiguous() -> None:
    root = Path(__file__).resolve().parents[2]
    app = start_workspace(
        AppTest.from_file(str(root / "app.py"), default_timeout=60).run()
    )
    frame = pd.DataFrame(
        {
            "house_id": [f"H{i // 2:02d}" for i in range(40)],
            "面积": range(40),
            "距离": [None if i % 10 == 0 else i for i in range(40)],
            "挂牌价": range(100, 140),
            "成交价": range(90, 130),
        }
    )
    app.file_uploader[0].upload(
        "repeated.csv", frame.to_csv(index=False).encode(), "text/csv"
    ).run()
    next(b for b in app.button if b.label.startswith("下一步")).click().run()
    choose_task(app, "regression")

    def run_button():
        return next(b for b in app.button if b.label.startswith("开始分析"))

    assert app.selectbox[0].value is None and run_button().disabled
    app.selectbox[0].set_value("成交价").run()
    split = next(
        box for box in app.selectbox if box.label == "怎样划分训练和验证记录？"
    )
    assert split.value is None and run_button().disabled
    split.set_value("group").run()
    assert not run_button().disabled
    assert app.multiselect[0].value == ["面积", "距离"]
    next(box for box in app.selectbox if box.label == "输入有空值时").set_value(
        "omit"
    ).run()
    start_analysis(app)
    result = app.session_state["experiment"]["summary"]
    assert result["features"] == ["面积"]
    assert result["preprocessing"]["omitted_missing_columns"] == ["距离"]
    assert result["split_column"] == "house_id"
