# codefacts

Static code-facts extractor for source repositories. Reads source files without executing or importing target code and outputs a deterministic JSON report of:

- `db_accesses`: database table reads/writes, `filter_columns`, `join_columns`, and literal `conditions`
- `log_writes` & `log_formats`: structured log fields (with column lineage where static) and log format strings
- `config_reads`: environment variables, config libraries, and mounted secret/config files
- `outbound_calls`: HTTP, gRPC, Kafka, AMQP, Redis, and client SDK calls

## Installation

Requires Python 3.12+.

```bash
uv sync
```

## CLI Usage

```bash
codefacts extract <dir> --out facts.json [--tables tables.txt] [--previous facts.json] [--llm]
codefacts version
codefacts score facts.json --truth truth.json
```

## Extending

- **Add a language:** implement `LanguageAnalyzer` (`src/codefacts/analyzer.py`) and register it via `register_analyzer` in `src/codefacts/languages/__init__.py`.
- **Add a client SDK:** register an `SdkSpec` via `register_sdk_spec` (`src/codefacts/registry.py`) without modifying core extraction logic.

## Development

```bash
uv run pytest -v
uv run ruff check .
uv run mypy src tests
```
