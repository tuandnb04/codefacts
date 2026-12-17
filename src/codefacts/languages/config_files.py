"""Analyzer for YAML and XML logging configuration files."""

import html
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

from codefacts.analyzer import AnalyzerContext, FileEntry, FileFacts
from codefacts.schema import LogFormat

_XML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_XML_DOCTYPE_RE = re.compile(
    r"<!DOCTYPE\b[^[>]*(?:\[[^\]]*\])?\s*>|<!ENTITY\b[^>]*>",
    re.IGNORECASE | re.DOTALL,
)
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

    def index_repo(self, files: list[FileEntry], ctx: AnalyzerContext) -> None:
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
        if "formatters" not in text and "logging" not in text:
            return
        try:
            docs = list(yaml.safe_load_all(text))
        except yaml.YAMLError:
            return
        lines = text.splitlines()
        for data in docs:
            if not isinstance(data, dict):
                continue
            logging_cfg = data.get("logging")
            if isinstance(logging_cfg, dict) and isinstance(logging_cfg.get("pattern"), dict):
                for key in ("console", "file"):
                    pat = logging_cfg["pattern"].get(key)
                    if isinstance(pat, str) and pat.strip():
                        line_no = self._find_line(lines, pat, skip_hash_comments=True)
                        facts.log_formats.append(LogFormat(file=rel_path, line=line_no, format=pat))
            formatters = data.get("formatters")
            if not isinstance(formatters, dict) and isinstance(logging_cfg, dict):
                formatters = logging_cfg.get("formatters")
            if not isinstance(formatters, dict):
                continue
            for fmt_cfg in formatters.values():
                if not isinstance(fmt_cfg, dict):
                    continue
                fmt = fmt_cfg.get("format")
                if isinstance(fmt, str) and fmt.strip():
                    line_no = self._find_line(lines, fmt, skip_hash_comments=True)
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
        used_lines: set[int] = set()

        def _add_pattern(raw: str | None) -> None:
            pat = raw.strip() if raw else ""
            if pat:
                line_no = self._find_line(
                    lines, pat, unescape_xml=True, used_lines=used_lines
                )
                facts.log_formats.append(
                    LogFormat(file=rel_path, line=line_no, format=pat)
                )

        has_json_layout = False
        for elem in root.iter():
            tag = _local_tag(elem.tag)
            if tag == "PatternLayout":
                _add_pattern(elem.attrib.get("pattern"))
            if tag in ("encoder", "layout", "PatternLayout"):
                for child in elem:
                    if _local_tag(child.tag).lower() == "pattern":
                        _add_pattern(child.text)
            elif tag == "JsonLayout":
                has_json_layout = True

        if has_json_layout:
            for match in _JSON_LAYOUT_RE.finditer(no_comments):
                line_no = no_comments[: match.start()].count("\n") + 1
                facts.log_formats.append(
                    LogFormat(file=rel_path, line=line_no, format=match.group(0).strip())
                )

    @staticmethod
    def _find_line(
        lines: list[str],
        needle: str,
        *,
        skip_hash_comments: bool = False,
        unescape_xml: bool = False,
        used_lines: set[int] | None = None,
    ) -> int:
        first_line = needle.splitlines()[0].strip() if needle else ""
        first_match: int | None = None
        for idx, line in enumerate(lines, start=1):
            if skip_hash_comments and line.lstrip().startswith("#"):
                continue
            haystack = html.unescape(line) if unescape_xml else line
            if needle in line or needle in haystack or (
                first_line and (first_line in line or first_line in haystack)
            ):
                if first_match is None:
                    first_match = idx
                if used_lines is None or idx not in used_lines:
                    if used_lines is not None:
                        used_lines.add(idx)
                    return idx
        return first_match if first_match is not None else 1
