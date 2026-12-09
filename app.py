"""Launch the WENXI Streamlit workspace."""

from importlib import import_module, reload

from simple_agent import ai_analysis, data_import, import_ui, tabular, web_app

# Streamlit reruns this script without restarting Python. Reload the UI module
# and its data checks so local edits become visible in the current session.
reload(data_import)
reload(tabular)
reload(import_module("simple_agent.analysis_plan"))
reload(import_ui)
reload(ai_analysis)
reload(web_app)
web_app.main()
