"""Built-in language and config-file analyzer registrations."""

from __future__ import annotations

from codefacts.config_files import ConfigFileAnalyzer
from codefacts.languages.python import PythonAnalyzer
from codefacts.registry import register_analyzer

register_analyzer(PythonAnalyzer)
register_analyzer(ConfigFileAnalyzer)
