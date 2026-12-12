PYTHON ?= uv run python

.PHONY: bench test lint typecheck

test:
	$(PYTHON) -m pytest -v

lint:
	$(PYTHON) -m ruff check .

typecheck:
	$(PYTHON) -m mypy src tests

bench:
	$(PYTHON) scripts/bench.py --repos-dir ../demorepos
