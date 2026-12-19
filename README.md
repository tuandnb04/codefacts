# codefacts

Static extractor for source repositories. Reads files without executing or importing target code and writes a JSON report of external touchpoints:

- `db_accesses`: table reads and writes, `filter_columns`, `join_columns`, and literal `conditions`
- `log_writes` and `log_formats`: structured log fields (with column lineage when static) and log format strings
- `config_reads`: environment variables, config libraries, and mounted secret or config files
- `outbound_calls`: HTTP, gRPC, Kafka, AMQP, Redis, and client SDK calls

## Install

Requires Python 3.12+.

```bash
uv sync
```

## CLI

```bash
codefacts extract <dir> --out facts.json [--tables tables.txt] [--previous facts.json] [--llm]
codefacts version
codefacts score facts.json --truth truth.json
```

`--llm` reads `CODEFACTS_LLM_HOOK=module:callable`, where the callable matches `(system: str, user: str) -> str`. From Python, pass `extract_repo(..., llm_complete=fn)` (`from codefacts import CompleteFn, extract_repo`).

## Benchmarks and Demo

`make bench` currently runs the three Python reference repositories (`saleor`, `dispatch`, and `microservices-demo` at their pinned commits) under `../demorepos`; `spring-petclinic-microservices` is reserved for the Java milestone:

```bash
make bench
make bench-llm   # needs CODEFACTS_LLM_HOOK=module:callable
python scripts/demo_microservices.py ../demorepos/microservices-demo --languages python
```

To export `--tables` from Saleor's Postgres container after migrations:

```bash
psql "$DATABASE_URL" -Atc "SELECT table_schema || '.' || table_name FROM information_schema.tables WHERE table_schema = 'public' ORDER BY 1;" > tables.txt
codefacts extract ../demorepos/saleor --tables tables.txt --out saleor.facts.json
```

## Output notes

- Client SDKs and gRPC calls use `method: "CALL"`.
- gRPC `path` is `Service/Method`. Client SDK `path` is `<sdk>/<operation>`, or `<sdk>/<service>.<operation>` for multi-service SDKs (`boto3`, `googleapiclient`), because the HTTP paths live inside the third-party package.
- `truth/*.json` uses the same schema with `analyzer_version: "manual-truth 1.0"` and `found_by: "rule"`.

## Docs

- [Extending codefacts](docs/EXTENDING.md)
- [Known limitations](docs/KNOWN_LIMITATIONS.md)

## Checks

```bash
uv run pytest -v
uv run ruff check .
uv run mypy src tests scripts
```
