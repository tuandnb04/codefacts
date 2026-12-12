# Known Deterministic Static-Analysis Limitations (M1)

`codefacts` M1 runs in **deterministic, read-only, offline** mode without executing target code or calling an LLM. Below are the known patterns that static rules cannot resolve (and how they are handled):

## 1. Dynamic Table Names from Runtime Configuration

- **Example (`microservices-demo/src/shoppingassistantservice/shoppingassistantservice.py`)**:

  ```python
  vectorstore = AlloyDBVectorStore.create_sync(
      engine=pg_engine,
      table_name=os.environ["ALLOYDB_TABLE_NAME"],
      ...
  )
  vectorstore.similarity_search(query)
  ```

- **Behavior**: Recorded in `unresolved` (`kind: "db_access"`, reason: `"VectorStore table_name comes from configuration variable"`).

## 2. URLs Passed as Untyped Arguments or Loaded from Database

- **Example (`saleor/webhook/transport/asynchronous/transport.py` / `dispatch/plugins/dispatch_zoom/client.py`)**:

  ```python
  def send_webhook(target_url: str, payload: bytes) -> None:
      requests.post(target_url, data=payload)
  ```

- **Behavior**: Recorded in `unresolved` (`kind: "outbound_call"`) when no static base/URL can be resolved in scope.

## 3. Dynamic Django Model Reflection / Untyped Model Parameters

- **Example**:

  ```python
  def count_rows(model_cls):
      return model_cls.objects.count()
  ```

- **Behavior**: Recorded in `unresolved` (`kind: "db_access"`, reason: `"Dynamic Django model 'model_cls' cannot be statically resolved"`) instead of inventing a false table name.

## 4. Standalone Manual CLI Client Scripts

- **Example (`microservices-demo/src/emailservice/email_client.py`, `src/recommendationservice/client.py`)**:
  These scripts create gRPC stubs targeting `localhost:8080` / `[::]:8080` for manual local testing and are excluded from `truth/microservices-demo.json`, whereas `codefacts` reports them as valid `grpc` `outbound_calls`.

## 5. Deferred to M2 & M3

- `--llm` resolution step for `db_accesses` and `log_writes` (M2).
- `--previous` incremental file-hash caching (M2).
- Go and Java language analyzers (M3).
