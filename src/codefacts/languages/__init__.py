from codefacts.languages.config_files import ConfigFileAnalyzer
from codefacts.languages.python import PythonAnalyzer
from codefacts.registry import register_analyzer


def register_builtin_analyzers() -> None:
    # TODO(M3): register GoAnalyzer and JavaAnalyzer once implemented
    register_analyzer(PythonAnalyzer)
    register_analyzer(ConfigFileAnalyzer)


register_builtin_analyzers()
