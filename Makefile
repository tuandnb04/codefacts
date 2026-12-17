PYTHON ?= uv run python

.PHONY: bench bench-llm test lint typecheck

test:
	$(PYTHON) -m pytest -v

lint:
	$(PYTHON) -m ruff check .

typecheck:
	$(PYTHON) -m mypy src tests scripts

bench:
	$(PYTHON) scripts/bench.py --repos-dir ../demorepos

bench-llm:
	$(PYTHON) scripts/bench.py --repos-dir ../demorepos --llm
