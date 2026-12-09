.PHONY: help install dev app test lint format

help:
	@echo 'Targets:'
	@echo '  install             Sync runtime dependencies with uv'
	@echo '  dev                 Sync project + dev dependencies with uv'
	@echo '  app                 Start the browser demo'
	@echo '  test                Run unit tests'
	@echo '  lint                Run Ruff checks'
	@echo '  format              Format with Ruff'

install:
	uv sync --no-dev

dev:
	uv sync

app:
	uv run streamlit run app.py

test:
	uv run python -m pytest tests/unit_tests -q

lint:
	uv run python -m ruff check src tests

format:
	uv run python -m ruff format src tests
