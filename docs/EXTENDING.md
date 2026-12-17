# Extending `codefacts`

Adding a new language or outbound client SDK does not require touching the core pipeline (`cli.py`, `scanner.py`, `schema.py`, `scorer.py`).

## Pipeline overview

`scanner.py` walks the target directory deterministically, skips test/vendor/build/generated paths, and hashes each file with `sha256`. `pipeline.py` runs Pass 1 (`index_repo`), incremental cache reuse (`cache.py`), Pass 2 (`extract_file`), and optional `--llm` resolution (`llm/resolver.py`).

Each analyzer implements `LanguageAnalyzer` (`src/codefacts/analyzer.py`):

- `suffixes: frozenset[str]`
- `index_repo(files, ctx) -> None` for repo-wide symbol, model, and wrapper indexing
- `extract_file(rel_path, abs_path, ctx) -> FileFacts` for per-file extraction

`CodeFactsReport` (`src/codefacts/schema.py`) merges `FileFacts`, deduplicates entries, and sorts every array by `(file, line)`.

## Adding a language

1. Add a package under `src/codefacts/languages/<lang>/` (for example `src/codefacts/languages/go/`).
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

3. Register it in `src/codefacts/languages/__init__.py`:

   ```python
   from codefacts.languages.go import GoAnalyzer
   from codefacts.registry import register_analyzer


   def register_builtin_analyzers() -> None:
       register_analyzer(PythonAnalyzer)
       register_analyzer(ConfigFileAnalyzer)
       register_analyzer(GoAnalyzer)
   ```

For `--llm` function-level snippet cutting on the new language, also register a `SnippetLanguageSpec` via `register_snippet_language(...)` in `src/codefacts/llm/snippets.py`.

## Plugging in an LLM provider

`codefacts` never hard-codes an LLM provider or makes direct network calls. Pass a `CompleteFn` (`Callable[[str, str], str]`) via Python or `CODEFACTS_LLM_HOOK`:

```python
from codefacts import extract_repo

report = extract_repo(repo_path, llm_complete=my_complete_fn)
```

Or from the CLI:

```bash
CODEFACTS_LLM_HOOK=my_pkg.llm:complete codefacts extract ./repo --out facts.json --llm
```

## Adding an outbound client SDK

Declare an `SdkSpec` (`src/codefacts/registry.py`) and register it with `register_sdk_spec`:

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

For builder-style SDKs that terminate a resource chain with a specific method (such as `.execute()`), set `terminal_method="execute"`; set `infer_untyped_dispatch=True` if helper functions pass untyped resource objects. Built-in Python SDK specs live in `src/codefacts/languages/python/client_specs.py`.
