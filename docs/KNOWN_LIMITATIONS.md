# Known Limitations

`codefacts` runs static analysis on source files without executing target code, importing project modules, or calling an LLM. The patterns below cannot be resolved statically and are recorded in `unresolved` or noted as known gaps.

## Dynamic table names from configuration

When a table or vector-store name comes from an environment variable or runtime config (for example, `microservices-demo/src/shoppingassistantservice/shoppingassistantservice.py`):

```python
vectorstore = AlloyDBVectorStore.create_sync(
    engine=pg_engine,
    table_name=os.environ["ALLOYDB_TABLE_NAME"],
    ...
)
vectorstore.similarity_search(query)
```

`codefacts` records an `unresolved` entry with `kind: "db_access"` and reason `"VectorStore table_name comes from configuration variable"`.

## URLs passed as untyped arguments or loaded from the database

When an HTTP call uses a URL parameter whose callers or values are not statically visible in scope (such as webhook targets loaded from the database in `saleor/webhook/transport/asynchronous/transport.py` or `dispatch/plugins/dispatch_zoom/client.py`):

```python
def send_webhook(target_url: str, payload: bytes) -> None:
    requests.post(target_url, data=payload)
```

`codefacts` records an `unresolved` entry with `kind: "outbound_call"` instead of guessing a base or path.

## Dynamic Django model parameters

When a helper accepts an untyped model class parameter:

```python
def count_rows(model_cls):
    return model_cls.objects.count()
```

`codefacts` records an `unresolved` entry with `kind: "db_access"` and reason `"Dynamic Django model 'model_cls' cannot be statically resolved"`.

## Standalone manual CLI scripts

Manual test scripts such as `microservices-demo/src/emailservice/email_client.py` and `src/recommendationservice/client.py` open gRPC channels to `localhost:8080` or `[::]:8080`. `codefacts` reports them as `grpc` `outbound_calls`, even though they are excluded from `truth/microservices-demo.json`.

## Not implemented yet

- `--llm` resolution for `db_accesses` and `log_writes`
- `--previous` incremental file-hash caching
- Go and Java language analyzers
