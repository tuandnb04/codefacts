"""Analyzer for YAML and XML logging configuration files."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

from codefacts.analyzer import AnalyzerContext, FileFacts
from codefacts.schema import LogFormat

_XML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_XML_DOCTYPE_RE = re.compile(r"<!(?:DOCTYPE|ENTITY)\b[^>]*>", re.IGNORECASE | re.DOTALL)
_JSON_LAYOUT_RE = re.compile(
    r"<(?:\w+:)?JsonLayout\b[^>]*?(?:/>|>.*?</(?:\w+:)?JsonLayout>)",
    re.DOTALL,
)
_XML_LOG_HINTS = ("PatternLayout", "JsonLayout", "<pattern", "<Pattern", "<encoder", "<layout")
_XML_LOG_ROOTS = frozenset({"configuration", "Configuration", "included"})


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


class ConfigFileAnalyzer:
    """Extracts log_formats from logging YAML and XML files (logback, log4j2)."""

    suffixes: frozenset[str] = frozenset({".yml", ".yaml", ".xml"})

    def index_repo(self, files: list[tuple[str, Path, str]], ctx: AnalyzerContext) -> None:
        return None

    def extract_file(self, rel_path: str, abs_path: Path, ctx: AnalyzerContext) -> FileFacts:
        facts = FileFacts()
        text = abs_path.read_text(encoding="utf-8", errors="ignore")
        suffix = abs_path.suffix.lower()
        if suffix in (".yml", ".yaml"):
            self._extract_yaml(rel_path, text, facts)
        elif suffix == ".xml":
            self._extract_xml(rel_path, text, facts)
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
        formatters = data.get("formatters")
        if not isinstance(formatters, dict) and isinstance(data.get("logging"), dict):
            formatters = data["logging"].get("formatters")
        if not isinstance(formatters, dict):
            return
        lines = text.splitlines()
        for fmt_cfg in formatters.values():
            if not isinstance(fmt_cfg, dict):
                continue
            fmt = fmt_cfg.get("format")
            if isinstance(fmt, str) and fmt.strip():
                line_no = self._find_line(lines, fmt)
                facts.log_formats.append(LogFormat(file=rel_path, line=line_no, format=fmt))

    def _extract_xml(self, rel_path: str, text: str, facts: FileFacts) -> None:
        if not any(hint in text for hint in _XML_LOG_HINTS):
            return
        no_comments = _XML_COMMENT_RE.sub(
            lambda m: "\n" * m.group(0).count("\n"),
            text,
        )
        sanitized = _XML_DOCTYPE_RE.sub("", no_comments)
        try:
            root = ET.fromstring(sanitized)
        except ET.ParseError:
            return
        if _local_tag(root.tag) not in _XML_LOG_ROOTS:
            return

        lines = no_comments.splitlines()
        has_json_layout = False
        for elem in root.iter():
            tag = _local_tag(elem.tag)
            if tag in ("encoder", "layout"):
                for child in elem:
                    if _local_tag(child.tag).lower() == "pattern" and child.text:
                        pat = child.text.strip()
                        if pat:
                            facts.log_formats.append(
                                LogFormat(
                                    file=rel_path,
                                    line=self._find_line(lines, pat),
                                    format=pat,
                                )
                            )
            elif tag == "PatternLayout":
                pat_attr = elem.attrib.get("pattern", "").strip()
                if pat_attr:
                    facts.log_formats.append(
                        LogFormat(
                            file=rel_path,
                            line=self._find_line(lines, pat_attr),
                            format=pat_attr,
                        )
                    )
                for child in elem:
                    if _local_tag(child.tag).lower() == "pattern" and child.text:
                        pat = child.text.strip()
                        if pat:
                            facts.log_formats.append(
                                LogFormat(
                                    file=rel_path,
                                    line=self._find_line(lines, pat),
                                    format=pat,
                                )
                            )
            elif tag == "JsonLayout":
                has_json_layout = True

        if has_json_layout:
            for match in _JSON_LAYOUT_RE.finditer(no_comments):
                line_no = no_comments[: match.start()].count("\n") + 1
                facts.log_formats.append(
                    LogFormat(file=rel_path, line=line_no, format=match.group(0).strip())
                )

    @staticmethod
    def _find_line(lines: list[str], needle: str) -> int:
        first_line = needle.splitlines()[0].strip() if needle else ""
        for idx, line in enumerate(lines, start=1):
            if needle in line or (first_line and first_line in line):
                return idx
        return 1
