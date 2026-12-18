"""Public Streamlit entry point for WENXI. No model credentials required."""

from pathlib import Path
import sys

# Community Cloud can install dependencies without installing the local package.
source = str(Path(__file__).resolve().parent / "src")
if source not in sys.path:
    sys.path.insert(0, source)

from simple_agent import web_app  # noqa: E402

web_app.main(public_demo=True)
