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

For `--llm`, set `CODEFACTS_LLM_HOOK=module:callable` where the callable implements `(system: str, user: str) -> str`, or call `extract_repo(..., llm_complete=fn)` from Python (`from codefacts import CompleteFn, extract_repo`).

## Benchmarking & Demo

```bash
make bench
make bench-llm   # requires CODEFACTS_LLM_HOOK=module:callable
python scripts/demo_microservices.py ../demorepos/microservices-demo --languages python
```

### Saleor Postgres `--tables` Demo

```bash
# Export schema.table list from Saleor's Postgres container after migrations
psql "$DATABASE_URL" -Atc "SELECT table_schema || '.' || table_name FROM information_schema.tables WHERE table_schema = 'public' ORDER BY 1;" > tables.txt
codefacts extract ../demorepos/saleor --tables tables.txt --out saleor.facts.json
```

## Output Conventions

- `outbound_calls` for client SDKs and gRPC use `method: "CALL"`.
- gRPC `path` uses `Service/Method`; client SDK `path` uses `<sdk>/<operation>` (or `<sdk>/<service>.<operation>` for multi-service SDKs such as `boto3` and `googleapiclient`), since underlying HTTP routes live inside the third-party library.
- `truth/*.json` follows the same report schema with `analyzer_version: "manual-truth 1.0"` and `found_by: "rule"` for deterministic scorer compatibility; confirm these conventions with reviewers before the 10% spot-check.

## Documentation

- [Extending codefacts (Languages & Client SDKs)](docs/EXTENDING.md)
- [Known Limitations](docs/KNOWN_LIMITATIONS.md)

## Development

```bash
uv run pytest -v
uv run ruff check .
uv run mypy src tests
```
