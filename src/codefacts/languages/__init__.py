from codefacts.languages.config_files import ConfigFileAnalyzer
from codefacts.languages.python import PythonAnalyzer
from codefacts.registry import register_analyzer


def register_builtin_analyzers() -> None:
    register_analyzer(PythonAnalyzer)
    register_analyzer(ConfigFileAnalyzer)
