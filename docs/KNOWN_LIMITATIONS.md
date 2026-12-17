# Known Limitations

`codefacts` reads source files statically without executing or importing target code. Targets that are only known at runtime are either recorded in `unresolved` or omitted as described below.

## Config-driven table or collection names

When a table or collection name comes from an env var or runtime config, static analysis cannot know the concrete table:

```python
vectorstore = AlloyDBVectorStore.create_sync(
    engine=pg_engine,
    table_name=os.environ["ALLOYDB_TABLE_NAME"],
    ...
)
vectorstore.similarity_search(query)
```

These call sites go into `unresolved` (`kind: "db_access"`).

## Dynamic HTTP targets

Calls whose URL comes from an untyped parameter, a database record (such as webhook subscriptions), or an external plugin config with no in-scope callers are recorded in `unresolved` (`kind: "outbound_call"`).

## Untyped Django models

Helpers that take an unannotated `model_cls` parameter (e.g. `model_cls.objects.count()`) cannot be tied to a table statically and are recorded in `unresolved` (`kind: "db_access"`).

## Standalone scripts in monorepos

Manual test scripts (such as `email_client.py` or `client.py` in `microservices-demo`) that open gRPC channels to `localhost:8080` or `[::]:8080` are still reported under `outbound_calls` because they are `.py` files outside `tests/`.

## Incremental cache (`--previous`)

`--previous` skips Pass 2 extraction for files whose `sha256` hash has not changed. If a callee or model definition changes in one file while a caller is unchanged, run without `--previous` for a full re-extraction.

## Optional `--llm` pass

`--llm` only resolves `unresolved` items with `kind` `"db_access"` or `"log_write"`, plus missing `from` lineage on `log_writes`. Any table or column not in `--tables` or indexed ORM schemas is dropped.

## Django `Meta.proxy` and multi-table inheritance

Proxy models and concrete multi-table model inheritance are not modeled; only `abstract = True` base fields and relations are propagated to subclasses.

## Composed SQL builders and ORM escape hatches

Queries assembled via `psycopg2.sql.SQL(...)`, Django `RawSQL(...)`, or `.extra(...)` are not evaluated into static SQL strings and fall back to `unresolved` (`kind: "db_access"`).

## Dynamic dispatch and reflection

Calls routed through `importlib.import_module(...)` or dynamic `getattr(...)` with non-literal attribute names cannot be resolved statically.

## Multi-file interprocedural assembly

URLs or SQL strings passed across multiple intermediate helper files (beyond direct HTTP wrapper functions and indexed SQL builders) may not be reconstructed statically.

## Pending languages

Go and Java analyzers are not implemented yet.
