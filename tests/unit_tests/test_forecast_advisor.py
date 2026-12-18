import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from simple_agent import task_advisor
from simple_agent.analysis_plan import build_forecast_plan
from simple_agent.tabular import run_experiment


def _monthly_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "月份": pd.date_range("2024-01-01", periods=24, freq="MS"),
            "销量": range(100, 124),
        }
    )


def test_forecast_keeps_the_latest_history_out_of_model_selection() -> None:
    df = _monthly_table()
    plan = build_forecast_plan(df, "销量", "月份", 3)
    result = run_experiment(df.iloc[::-1], plan.config)
    summary = result["summary"]
    assert summary["selected_model"] == "线性趋势"
    assert summary["holdout"]["mae"] == pytest.approx(0, abs=1e-10)
    assert summary["baseline_holdout_mae"] == pytest.approx(2)
    assert result["forecast"]["时间"].tolist() == list(
        pd.date_range("2026-01-01", periods=3, freq="MS")
    )
    assert result["forecast"]["预测值"].to_numpy() == pytest.approx([124, 125, 126])
    df.loc[21:, "销量"] += 1000
    changed = run_experiment(df, plan.config)["summary"]
    assert changed["candidate_comparison"] == summary["candidate_comparison"]
    assert changed["holdout"]["mae"] == pytest.approx(1000)


def test_forecast_rejects_missing_periods_and_duplicate_timestamps() -> None:
    df = _monthly_table()
    assert "缺期" in build_forecast_plan(df.drop(3), "销量", "月份", 3).blockers[0]
    df.loc[3, "月份"] = df.loc[2, "月份"]
    assert "重复" in build_forecast_plan(df, "销量", "月份", 3).blockers[0]
    assert (
        "至少需要" in build_forecast_plan(df.iloc[4:12], "销量", "月份", 3).blockers[0]
    )


def test_advisor_loads_skill_and_validates_forecast_with_aggregates_only(
    monkeypatch,
) -> None:
    monkeypatch.setenv("SILICONFLOW_API_KEY", "test-key")
    df = _monthly_table().assign(备注="唯一机密样例")

    def complete(messages, *, max_tokens, json_mode):
        assert json_mode is True and max_tokens > 0
        assert "wenxi-task-advisor" in messages[0]["content"]
        assert "唯一机密样例" not in messages[1]["content"]
        assert "2024-01" not in messages[1]["content"]
        assert json.loads(messages[1]["content"])["table"]["rows"] in {23, 24}
        return json.dumps(
            {
                "status": "recommend",
                "task": "forecasting",
                "target": "销量",
                "time_column": "月份",
                "horizon": 3,
                "message": "按月预测销量。",
            }
        )

    monkeypatch.setattr(task_advisor, "chat_completion", complete)
    assert task_advisor.request_advice(df, "预测未来三个月销量").horizon == 3
    advice = task_advisor.request_advice(df.drop(3), "预测未来三个月销量")
    assert advice.status == "unavailable"
    assert "缺期" in advice.message


def test_forecast_and_editable_advice_reach_real_results_in_streamlit(
    monkeypatch,
) -> None:
    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("SILICONFLOW_API_KEY", "test-key")

    def complete(messages, *, max_tokens, json_mode):
        assert json_mode is True and max_tokens > 0
        request = json.loads(messages[1]["content"])
        if request["goal"] == "预测以后销量" and not request["clarification"]:
            reply = {"status": "clarify", "message": "想预测未来几个月？"}
        else:
            horizon = 3 if request["clarification"] else 2
            reply = {
                "status": "recommend",
                "task": "forecasting",
                "target": "销量",
                "time_column": "月份",
                "horizon": horizon,
                "message": "按月预测销量。",
            }
        return json.dumps(reply)

    monkeypatch.setattr(task_advisor, "chat_completion", complete)
    app = AppTest.from_file(str(root / "app.py"), default_timeout=60).run()
    next(b for b in app.button if "立即开始" in b.label).click().run()
    app.file_uploader[0].upload(
        "月份销量.csv", _monthly_table().to_csv(index=False).encode(), "text/csv"
    ).run()
    next(b for b in app.button if b.label.startswith("下一步")).click().run()

    def request_advice() -> None:
        next(
            b for b in app.button if (b.key or "").startswith("advisor-request-")
        ).click().run()

    goal = next(t for t in app.text_area if (t.key or "").startswith("advisor-goal-"))
    goal.set_value("预测以后销量").run()
    request_advice()
    next(t for t in app.text_input if t.label == "补充说明").set_value("3 个月").run()
    request_advice()
    assert app.radio[0].value == "forecasting"
    assert app.number_input[0].value == 3
    assert app.session_state.get("experiment") is None

    next(
        t for t in app.text_area if (t.key or "").startswith("advisor-goal-")
    ).set_value("未来 2 个月销量").run()
    request_advice()
    assert app.number_input[0].value == 2
    assert not app.exception
    next(b for b in app.button if b.label.startswith("开始分析")).click().run()
    assert app.session_state["view"] == "compare"
    assert {metric.label for metric in app.metric} == {
        "测试集平均误差",
        "最近一期基线误差",
    }
    next(b for b in app.button if b.label.startswith("下一步")).click().run()
    assert "预测值" in app.dataframe[0].value
    next(b for b in app.button if b.label.startswith("下一步")).click().run()
    assert {button.label for button in app.get("download_button")} == {
        "下载未来预测 CSV",
        "下载实验摘要 JSON",
    }
    assert not app.exception
