# Known Limitations

`codefacts` inspects source files statically without executing or importing target code. Anything whose destination is only decided at runtime is either recorded in `unresolved` or left out as noted below.

## Config-driven table or collection names

When a table or vector-store collection is read from environment variables or runtime configuration, the static pass cannot know the concrete table name:

```python
vectorstore = AlloyDBVectorStore.create_sync(
    engine=pg_engine,
    table_name=os.environ["ALLOYDB_TABLE_NAME"],
    ...
)
vectorstore.similarity_search(query)
```

These sites are emitted as `unresolved` (`kind: "db_access"`) rather than guessed.

## Dynamic HTTP targets

Calls whose URL comes from an untyped parameter, a database record (such as webhook subscriptions), or an external plugin configuration without in-scope callers are flagged under `unresolved` (`kind: "outbound_call"`).

## Untyped Django models

Helper functions that accept a bare `model_cls` parameter without type annotations (e.g. `model_cls.objects.count()`) cannot be tied to a concrete table statically and are logged as `unresolved` (`kind: "db_access"`).

## Standalone scripts in monorepos

Manual test scripts (for example `email_client.py` or `client.py` in `microservices-demo`) that open gRPC channels to `localhost:8080` or `[::]:8080` are still reported as `outbound_calls` because they are valid `.py` files outside `tests/`.

## Incremental cache (`--previous`)

`--previous` skips Pass 2 extraction for files whose `sha256` digest is unchanged. If a callee or model definition changes in one file while an unchanged caller relies on it, run without `--previous` for a full re-extraction.

## Optional `--llm` pass

`--llm` only resolves `unresolved` items with `kind` `"db_access"` or `"log_write"` and fills missing `from` lineage on `log_writes`. Any table or column not present in `--tables` or indexed ORM schemas is discarded.

## Pending languages

Go and Java analyzers are not implemented yet (planned for M3).
