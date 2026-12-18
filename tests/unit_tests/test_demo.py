"""Public examples must run without access to a configured AI service."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from simple_agent import web_app


@pytest.mark.parametrize(
    "task", ["forecasting", "classification", "regression", "clustering"]
)
def test_demo_example_reaches_downloads_without_ai(task, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("The public demo must not load credentials or offer model calls")

    monkeypatch.setenv("SILICONFLOW_API_KEY", "test-only")
    for name in (
        "load_dotenv",
        "_advisor_panel",
        "_ai_result_panel",
        "request_advice",
        "explain_run",
    ):
        monkeypatch.setattr(web_app, name, unexpected)

    entry = Path(__file__).resolve().parents[2] / "demo.py"
    app = AppTest.from_file(str(entry), default_timeout=60).run()

    def click(label):
        next(b for b in app.button if b.label.startswith(label)).click().run()
        assert not app.exception

    click("立即开始")
    assert app.file_uploader
    next(b for b in app.button if b.key == f"demo-{task}").click().run()
    assert app.session_state["view"] == "data"
    click("下一步")
    assert app.radio[0].value == task
    assert not app.text_area
    click("开始分析")
    assert app.session_state["experiment"]["summary"]["task"] == task
    click("下一步")
    click("下一步")
    assert len(app.get("download_button")) == 2
    assert not any("AI" in b.label for b in app.button)
    click("完成分析并返回首页")
    assert app.session_state.get("active_upload") is None
