# Extending `codefacts`

Adding a language or client SDK does not require changes to `cli.py`, `scanner.py`, `schema.py`, or `scorer.py`.

## Pipeline

`scanner.py` walks the repo, skips test/vendor/build/generated paths, and hashes each file with `sha256`. `pipeline.py` runs `index_repo` (Pass 1), loads `--previous` cache entries (`cache.py`), runs `extract_file` on changed files (Pass 2), and optionally runs `--llm` (`llm/resolver.py`).

Analyzers implement `LanguageAnalyzer` (`src/codefacts/analyzer.py`):

- `suffixes: frozenset[str]`
- `index_repo(files, ctx) -> None` for repo-wide models, symbols, and wrappers
- `extract_file(rel_path, abs_path, ctx) -> FileFacts` for per-file extraction

`CodeFactsReport` (`src/codefacts/schema.py`) merges `FileFacts`, deduplicates entries, and sorts every array by `(file, line)`.

## Adding a language

1. Create `src/codefacts/languages/<lang>/` (for example `src/codefacts/languages/go/`).
2. Implement `LanguageAnalyzer`:

   ```python
   from pathlib import Path
   from codefacts.analyzer import AnalyzerContext, FileFacts


   class GoAnalyzer:
       suffixes: frozenset[str] = frozenset({".go"})

       def index_repo(self, files: list[tuple[str, Path, str]], ctx: AnalyzerContext) -> None: ...

       def extract_file(self, rel_path: str, abs_path: Path, ctx: AnalyzerContext) -> FileFacts:
           return FileFacts()
   ```

3. Register it in `src/codefacts/languages/__init__.py` inside `register_builtin_analyzers()` (which is called explicitly by `extract_repo`):

   ```python
   from codefacts.languages.go import GoAnalyzer
   from codefacts.registry import register_analyzer


   def register_builtin_analyzers() -> None:
       register_analyzer(PythonAnalyzer)
       register_analyzer(ConfigFileAnalyzer)
       register_analyzer(GoAnalyzer)
   ```

If `--llm` should cut function-level snippets for the new language, also call `register_snippet_language(...)` (imported from `codefacts.llm.snippets`) from the language package (optionally passing `enclosing_name_fn` for custom receiver/method formatting).

## Shared core utilities for new languages

- `codefacts.ts_utils`:
  - Parse caching: `TreeCache` (shared Pass 1/Pass 2 tree-sitter parse cache).
  - AST traversal & naming: `node_text`, `field_text`, `walk`, `walk_scope`, `contains_identifier`, `enclosing_name`, `camel_to_snake`, `ident_tokens`.
  - URL & config helpers: `split_url_base_path`, `join_url_paths`, `HTTP_METHODS`, `MOUNTED_CONFIG_PREFIXES`.
- `codefacts.sql_extract`: `SQL_KEYWORDS` and `extract_sql_facts(...)` for sqlglot-based SQL parsing and `--tables` whitelist resolution.
- `AnalyzerContext` (`src/codefacts/analyzer.py`): `resolve_table(...)` and `register_table_schema(...)`.

## Custom LLM hook

`codefacts` makes no direct network calls and does not hard-code a provider. Pass a `CompleteFn` (`Callable[[str, str], str]`) from Python or via `CODEFACTS_LLM_HOOK`:

```python
from codefacts import extract_repo

report = extract_repo(repo_path, llm_complete=my_complete_fn)
```

```bash
CODEFACTS_LLM_HOOK=my_pkg.llm:complete codefacts extract ./repo --out facts.json --llm
```

## Adding a client SDK

Define an `SdkSpec` (`src/codefacts/registry.py`), or `PythonSdkSpec` (`src/codefacts/languages/python/client_specs.py`) for Python-specific `class_suffixes`, `subresource_attrs`, or `dispatch_methods`, and register it with `register_sdk_spec`. If an SDK exposes package-scoped URL constants (e.g., `SANDBOX` / `PRODUCTION`), register them separately with `register_url_constants(...)`.

```python
from codefacts.registry import SdkSpec, register_sdk_spec

register_sdk_spec(
    SdkSpec(
        name="sendgrid",
        imports=("sendgrid",),
        client_classes=("SendGridAPIClient",),
        allow_methods=frozenset({"send"}),
    )
)
```

Set `terminal_method="execute"` for builder-style SDKs that end a chain with one call, and `infer_untyped_dispatch=True` when helpers pass untyped resource objects. Built-in Python specs are in `src/codefacts/languages/python/client_specs.py`.
