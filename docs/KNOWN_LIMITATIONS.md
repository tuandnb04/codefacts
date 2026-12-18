# Known Limitations

`codefacts` analyzes source files statically without executing or importing target code. Targets that are only known at runtime are either recorded in `unresolved` or omitted.

## Database & ORM

When a table or vector collection name comes from an env var or runtime config, static analysis cannot know the concrete target, so the call site is recorded in `unresolved` (`kind: "db_access"`):

```python
import os
from langchain_postgres import PGVector

vectorstore = PGVector.from_existing_index(
    embedding=embeddings,
    collection_name=os.environ["VECTOR_COLLECTION"],
)
vectorstore.similarity_search(query)
```

- Helpers taking an unannotated `model_cls` parameter (such as `model_cls.objects.count()`) cannot be tied to a table statically and go to `unresolved` (`kind: "db_access"`).
- Only `abstract = True` base fields and relations are propagated to Django subclasses; `Meta.proxy` and concrete multi-table inheritance are not modeled.
- Queries assembled via `psycopg2.sql.SQL(...)`, Django `RawSQL(...)`, or `.extra(...)` are not evaluated into static SQL strings and fall back to `unresolved` (`kind: "db_access"`).

## Outbound & Dynamic Targets

- Calls whose URL comes from an untyped parameter, a database record (such as webhook subscriptions), or an external plugin config with no in-scope callers are recorded in `unresolved` (`kind: "outbound_call"`).
- Dynamic dispatch via `importlib.import_module(...)` or `getattr(...)` with non-literal attribute names cannot be resolved statically.
- URLs or SQL strings assembled across multiple intermediate helper files (beyond direct HTTP wrapper functions and indexed SQL builders) may not be reconstructed statically.

## Incremental Cache & Optional `--llm`

- `--previous` skips Pass 2 extraction for files whose `sha256` hash has not changed. If a callee or model definition changes in one file while a caller is unchanged, run without `--previous` for a full re-extraction.
- `--llm` only resolves `unresolved` items with `kind` `"db_access"` or `"log_write"`, plus missing `from` lineage on `log_writes`. Any table or column not in `--tables` or indexed ORM schemas is dropped.

## Language Coverage

Go and Java analyzers are not implemented yet.
