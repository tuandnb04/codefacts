# Extending `codefacts`

Adding a new programming language or outbound client SDK does not require editing the core pipeline (`cli.py`, `scanner.py`, `schema.py`, `scorer.py`).

## Pipeline overview

`scanner.py` walks the repository deterministically, skips test, vendor, build, and generated directories, and hashes each file with `sha256`. `pipeline.py` orchestrates Pass 1 (`index_repo`), incremental cache reuse (`cache.py`), Pass 2 (`extract_file`), and optional `--llm` resolution (`llm/resolver.py`). Language and config analyzers implement `LanguageAnalyzer` (`src/codefacts/analyzer.py`):

- `suffixes: frozenset[str]`
- `index_repo(files, ctx) -> None` for repository-wide symbol, model, and wrapper indexing
- `extract_file(rel_path, abs_path, ctx) -> FileFacts` for per-file extraction

`CodeFactsReport` (`src/codefacts/schema.py`) merges `FileFacts`, deduplicates entries, and sorts every array by `(file, line)`.

## Adding a language

1. Create a package under `src/codefacts/languages/<lang>/` (for example, `src/codefacts/languages/go/`).
2. Implement `LanguageAnalyzer`:

   ```python
   from pathlib import Path
   from codefacts.analyzer import AnalyzerContext, FileFacts


   class GoAnalyzer:
       suffixes: frozenset[str] = frozenset({".go"})

       def index_repo(self, files: list[tuple[str, Path, str]], ctx: AnalyzerContext) -> None:
           # Parse Go files and index structs, interfaces, and wrappers.
           ...

       def extract_file(self, rel_path: str, abs_path: Path, ctx: AnalyzerContext) -> FileFacts:
           # Extract db_accesses, log_writes, log_formats, config_reads, outbound_calls, unresolved.
           return FileFacts()
   ```

3. Register the analyzer in `src/codefacts/languages/__init__.py`:

```python
from codefacts.languages.go import GoAnalyzer
from codefacts.registry import register_analyzer


def register_builtin_analyzers() -> None:
    register_analyzer(PythonAnalyzer)
    register_analyzer(ConfigFileAnalyzer)
    register_analyzer(GoAnalyzer)
```

To enable tree-sitter function-level snippet cutting for `--llm` on a new language, also register a `SnippetLanguageSpec` via `register_snippet_language(...)` (`src/codefacts/llm/snippets.py`).

## Plugging in an LLM provider

`codefacts` never hard-codes an LLM provider or makes direct network calls. Supply a `CompleteFn` (`Callable[[str, str], str]`) either via Python or via `CODEFACTS_LLM_HOOK`:

```python
from codefacts import extract_repo

report = extract_repo(repo_path, llm_complete=my_complete_fn)
```

Or from the CLI:

```bash
CODEFACTS_LLM_HOOK=my_pkg.llm:complete codefacts extract ./repo --out facts.json --llm
```

## Adding an outbound client SDK

Client SDKs are declared with `SdkSpec` (`src/codefacts/registry.py`) and registered via `register_sdk_spec`:

```python
from codefacts.registry import SdkSpec, register_sdk_spec

register_sdk_spec(
    SdkSpec(
        name="twilio",
        imports=("twilio", "twilio.rest"),
        client_classes=("Client",),
        chained_resource_style=True,
        allow_methods=frozenset({"create", "fetch", "list", "update", "delete"}),
    )
)
```

Built-in Python SDK specs live in `src/codefacts/languages/python/client_specs.py`. External callers or plugins can also call `register_sdk_spec(...)` at startup.
