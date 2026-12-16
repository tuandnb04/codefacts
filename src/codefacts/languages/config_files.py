"""Analyzer for YAML logging configuration files."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import yaml

from codefacts.analyzer import AnalyzerContext, FileFacts
from codefacts.schema import LogFormat


class ConfigFileAnalyzer:
    """Extracts log_formats from logging.yaml files."""

    suffixes: frozenset[str] = frozenset({".yml", ".yaml"})

    def index_repo(self, files: list[tuple[str, Path, str]], ctx: AnalyzerContext) -> None:
        return None

    def extract_file(self, rel_path: str, abs_path: Path, ctx: AnalyzerContext) -> FileFacts:
        facts = FileFacts()
        text = abs_path.read_text(encoding="utf-8", errors="ignore")
        if abs_path.suffix.lower() in (".yml", ".yaml"):
            self._extract_yaml(rel_path, text, facts)
        return facts

    def _extract_yaml(self, rel_path: str, text: str, facts: FileFacts) -> None:
        if "formatters" not in text:
            return
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError:
            return
        if not isinstance(data, dict):
            return
        data = cast(dict[str, object], data)
        formatters: object = data.get("formatters")
        if not isinstance(formatters, dict) and isinstance(data.get("logging"), dict):
            formatters = cast(dict[str, object], data["logging"]).get("formatters")
        if not isinstance(formatters, dict):
            return
        lines = text.splitlines()
        for fmt_cfg in cast(dict[str, object], formatters).values():
            if not isinstance(fmt_cfg, dict):
                continue
            fmt = cast(dict[str, object], fmt_cfg).get("format")
            if isinstance(fmt, str) and fmt.strip():
                line_no = self._find_line(lines, fmt)
                facts.log_formats.append(LogFormat(file=rel_path, line=line_no, format=fmt))

    @staticmethod
    def _find_line(lines: list[str], needle: str) -> int:
        for idx, line in enumerate(lines, start=1):
            if needle in line:
                return idx
        return 1
