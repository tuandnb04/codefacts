# Extending `codefacts`

`codefacts` is designed so that adding a new programming language or a new outbound client SDK does **not** require modifying the core extraction pipeline (`cli.py`, `scanner.py`, `schema.py`, `scorer.py`).

## Architecture Overview

1. **File discovery (`src/codefacts/scanner.py`)**: deterministically walks the repository, skips test/vendor/build/generated directories, and computes `sha256` digests.
2. **Language & config analyzers (`src/codefacts/analyzer.py`, `src/codefacts/registry.py`)**: implement the `LanguageAnalyzer` protocol:
   - `suffixes: frozenset[str]`
   - `index_repo(files, ctx) -> None` (Pass 1: repository-wide symbol/model/wrapper indexing)
   - `extract_file(rel_path, abs_path, ctx) -> FileFacts` (Pass 2: per-file deterministic extraction)
3. **Output (`src/codefacts/schema.py`)**: merges `FileFacts` into `CodeFactsReport`, deduplicates, and sorts deterministically by `(file, line)`.

---

## 1. Adding a New Language

1. Create a package under `src/codefacts/languages/<lang>/` (e.g. `src/codefacts/languages/go/`).
2. Implement `LanguageAnalyzer`:

```python
from pathlib import Path
from codefacts.analyzer import AnalyzerContext, FileFacts

class GoAnalyzer:
    suffixes: frozenset[str] = frozenset({".go"})

    def index_repo(self, files: list[tuple[str, Path, str]], ctx: AnalyzerContext) -> None:
        # Pass 1: parse Go files with tree-sitter-go, index structs/interfaces/wrappers
        ...

    def extract_file(self, rel_path: str, abs_path: Path, ctx: AnalyzerContext) -> FileFacts:
        # Pass 2: extract db_accesses, log_writes, log_formats, config_reads, outbound_calls, unresolved
        return FileFacts()
```

3. Register it in `src/codefacts/languages/__init__.py`:

```python
from codefacts.languages.go import GoAnalyzer
from codefacts.registry import register_analyzer

register_analyzer(GoAnalyzer)
```

No changes to `cli.py`, `scanner.py`, or `schema.py` are needed.

---

## 2. Adding a New Outbound Client SDK

Client SDKs are declared via `SdkSpec` (`src/codefacts/registry.py`) and registered via `register_sdk_spec`:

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

Built-in Python SDKs live in `src/codefacts/languages/python/client_specs.py`. External callers or plugins can also call `register_sdk_spec(...)` at startup without editing core code.
