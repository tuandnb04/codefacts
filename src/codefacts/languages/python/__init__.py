"""Python static analyzer orchestrating Pass 1 index and Pass 2 extractors."""

from pathlib import Path

from codefacts.analyzer import AnalyzerContext, FileEntry, FileFacts
from codefacts.languages.python.ast_utils import PY_LANGUAGE, ScopeCache, parse_imports
from codefacts.languages.python.client_specs import register_builtin_sdks
from codefacts.languages.python.config_extractor import extract_config_reads
from codefacts.languages.python.db import extract_db_accesses
from codefacts.languages.python.indexing import RepoIndex, build_repo_index
from codefacts.languages.python.log_extractor import extract_logs
from codefacts.languages.python.outbound import extract_outbound_calls
from codefacts.llm.snippets import SnippetLanguageSpec, register_snippet_language
from codefacts.ts_utils import TreeCache


def register_python_builtins() -> None:
    """Register built-in Python SDK specs and LLM snippet language rules."""
    register_builtin_sdks()
    register_snippet_language(
        (".py",),
        SnippetLanguageSpec(
            language=PY_LANGUAGE,
            func_types=frozenset({"function_definition"}),
            class_types=frozenset({"class_definition"}),
            import_types=frozenset({"import_statement", "import_from_statement"}),
            wrapper_types=frozenset({"decorated_definition"}),
        ),
    )


class PythonAnalyzer:
    """Two-pass deterministic Python analyzer."""

    suffixes: frozenset[str] = frozenset({".py"})

    def __init__(self) -> None:
        self._trees = TreeCache(PY_LANGUAGE)
        self._index = RepoIndex()

    def index_repo(self, files: list[FileEntry], ctx: AnalyzerContext) -> None:
        """Pass 1: index ORM models, schemas, wrappers, constants, and helpers."""
        trees = self._trees.parse_all(files)
        self._index = build_repo_index(files, ctx, trees)
        for dj in self._index.orm.django_models_by_file.values():
            if not dj.abstract:
                ctx.register_table_schema(dj.table, dj.fields, pk_column=dj.pk_column)
        for sa in self._index.orm.sa_models_by_file.values():
            ctx.register_table_schema(sa.table, sa.columns, pk_column=sa.pk_column)

    def extract_file(self, rel_path: str, abs_path: Path, ctx: AnalyzerContext) -> FileFacts:
        """Pass 2: extract all four fact types + unresolved items for a Python file."""
        src, tree = self._trees.get(rel_path, abs_path)

        imap = self._index.imports_by_file.get(rel_path) or parse_imports(tree, src, rel_path)
        consts = self._index.resolve_consts_for_file(rel_path, imap)
        scopes = ScopeCache(tree, src, consts)
        local_config_names: set[str] = set()

        config_reads, cfg_unres = extract_config_reads(
            rel_path, tree, src, imap, self._index, local_config_names, scopes=scopes
        )
        db_accesses, db_unres = extract_db_accesses(
            rel_path, tree, src, imap, self._index, ctx, scopes=scopes
        )
        outbound_calls, out_unres = extract_outbound_calls(
            rel_path, tree, src, imap, self._index, local_config_names, scopes=scopes
        )
        log_writes, log_formats, log_unres = extract_logs(
            rel_path, tree, src, self._index, imap=imap, scopes=scopes
        )

        return FileFacts(
            db_accesses=db_accesses,
            log_writes=log_writes,
            log_formats=log_formats,
            config_reads=config_reads,
            outbound_calls=outbound_calls,
            unresolved=cfg_unres + db_unres + out_unres + log_unres,
        )
