"""Tests for config_reads extraction."""

from __future__ import annotations

import pytest

from tests.conftest import ExtractFn


def test_env_vars_and_config_libraries(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg/settings.py": """import os
from pathlib import Path
from starlette.config import Config
from pydantic_settings import BaseSettings, SettingsConfigDict
from environs import Env
import dj_database_url

os.environ["WRITE_ONLY"] = "1"
dyn = "FOO"
_ = os.environ[dyn]

def get_bool_from_env(name: str, default: bool) -> bool:
    return os.environ.get(name, str(default)).lower() == "true"

DEBUG = get_bool_from_env("DEBUG", True)
PORT = int(os.getenv("PORT", "8080"))
if "FEATURE_X" in os.environ:
    pass

cfg = Config(".env")
SECRET = cfg("SECRET_KEY")

env = Env()
TIMEOUT = env.int("TIMEOUT", default=30)

DATABASES = {
    "default": dj_database_url.config(env="DATABASE_URL", default="postgres://localhost/db")
}

with open("/run/secrets/db_password") as f:
    DB_PASS = f.read()

class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="APP_")
    host: str = "0.0.0.0"
"""
        }
    )
    vars_found = {c["variable"]: c for c in data["config_reads"]}

    assert "WRITE_ONLY" not in vars_found
    assert "dyn" not in vars_found
    assert "DEBUG" in vars_found
    assert vars_found["PORT"]["name"] == "PORT"
    assert "FEATURE_X" in vars_found
    assert vars_found["SECRET_KEY"]["required"] is True
    assert vars_found["TIMEOUT"]["default"] == "30"
    assert vars_found["DATABASE_URL"]["name"] == "DATABASES.default"
    assert "/run/secrets/db_password" in vars_found
    assert "APP_HOST" in vars_found


def test_direct_env_imports_and_cross_file_base(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/cfg.py": """from os import getenv, environ
from pydantic import BaseSettings
from decouple import config as env_config

A = getenv("VAR_A")
B = environ["VAR_B"]
C = environ.get("VAR_C", "def_c")
D = env_config("DECOUPLE_VAR", default="x")

class V1Settings(BaseSettings):
    db_host: str = "localhost"
    class Config:
        env_prefix = "MYAPP_"
""",
            "app/caller.py": """import requests
from app.cfg import A

def call() -> None:
    requests.post(f"{A}/v2/items")
""",
        }
    )
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert by_var["VAR_A"]["required"] is False
    assert by_var["VAR_B"]["required"] is True
    assert by_var["VAR_C"]["default"] == "def_c"
    assert by_var["DECOUPLE_VAR"]["default"] == "x"
    assert "MYAPP_DB_HOST" in by_var
    assert any(c["base"] == "A" and c["path"] == "/v2/items" for c in data["outbound_calls"])


@pytest.mark.parametrize(
    ("secret_path", "expr"),
    [
        ("/run/secrets/db_password", 'Path("/run/secrets/db_password").read_text().strip()'),
        ("/etc/ssl/cert.pem", 'pathlib.Path("/etc/ssl/cert.pem").read_text()'),
        ("/secrets/api_key", 'Path("/secrets/api_key").read_text()'),
    ],
)
def test_mounted_secret_paths(extract: ExtractFn, secret_path: str, expr: str) -> None:
    data = extract(
        {
            "cfg.py": f"from pathlib import Path\nimport pathlib\nVAL = {expr}\n",
        }
    )
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert by_var[secret_path]["name"] == "VAL"


def test_env_comparison_assignment(extract: ExtractFn) -> None:
    data = extract({"cfg.py": 'import os\nIS_PROD = os.getenv("ENV") == "prod"\n'})
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert by_var["ENV"]["name"] == "IS_PROD"


def test_environs_direct_call(extract: ExtractFn) -> None:
    data = extract(
        {"svc.py": 'from environs import Env\nenv = Env()\nDIRECT = env("DIRECT_ENV_VAR")\n'}
    )
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert by_var["DIRECT_ENV_VAR"]["name"] == "DIRECT"


def test_pydantic_default_factory(extract: ExtractFn) -> None:
    data = extract(
        {
            "svc.py": (
                "from pydantic import Field\n"
                "from pydantic_settings import BaseSettings\n\n"
                "class SvcSettings(BaseSettings):\n"
                "    tags: list[str] = Field(default_factory=list)\n"
            )
        }
    )
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert by_var["TAGS"]["required"] is False


def test_environ_in_guard_dedup(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg.py": (
                "import os\n"
                'if "FEATURE_FLAG" in os.environ:\n'
                '    FLAG = os.environ.get("FEATURE_FLAG", "off")\n'
            )
        }
    )
    by_var = [c for c in data["config_reads"] if c["variable"] == "FEATURE_FLAG"]
    assert len(by_var) == 1
    assert by_var[0]["name"] == "FLAG"


def test_const_dict_key_name(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg.py": (
                "import os\n"
                'AUTH_KEY = "auth"\n'
                'SECRETS = {AUTH_KEY: os.environ["API_SECRET"]}\n'
            )
        }
    )
    secret = [c for c in data["config_reads"] if c["variable"] == "API_SECRET"][0]
    assert secret["name"] == "SECRETS.auth"


def test_inherited_base_settings(extract: ExtractFn) -> None:
    data = extract(
        {
            "base_cfg.py": (
                "from pydantic_settings import BaseSettings\n\n"
                "class CommonSettings(BaseSettings):\n"
                "    service_name: str = 'billing'\n"
            ),
            "app_cfg.py": (
                "from pydantic_settings import SettingsConfigDict\n"
                "from base_cfg import CommonSettings\n\n"
                "class AppSettings(CommonSettings):\n"
                "    model_config = SettingsConfigDict(env_prefix='APP_')\n"
                "    timeout: int = 30\n"
            ),
        }
    )
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert by_var["SERVICE_NAME"]["name"] == "service_name"
    assert by_var["SERVICE_NAME"]["default"] == "billing"
    assert by_var["APP_TIMEOUT"]["default"] == "30"


def test_non_literal_defaults_empty(extract: ExtractFn) -> None:
    data = extract(
        {
            "app_cfg.py": (
                "import os\n"
                "from pydantic_settings import BaseSettings, SettingsConfigDict\n\n"
                "def make_default() -> str:\n"
                "    return 'fallback'\n\n"
                "class AppSettings(BaseSettings):\n"
                "    model_config = SettingsConfigDict(env_prefix='APP_')\n"
                "    dynamic_key: str = make_default()\n\n"
                "TOKEN = os.getenv('API_TOKEN', make_default())\n"
            )
        }
    )
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert by_var["APP_DYNAMIC_KEY"]["default"] == ""
    assert by_var["API_TOKEN"]["name"] == "TOKEN"
    assert by_var["API_TOKEN"]["default"] == ""


def test_non_config_classes_ignored(extract: ExtractFn) -> None:
    data = extract(
        {
            "other.py": """from botocore.config import Config as BotoConfig
import uvicorn

class Config:
    def __init__(self, path: str) -> None:
        self.path = path
    def __call__(self, key: str) -> str:
        return key

class Env:
    def str(self, key: str) -> str:
        return key

b = BotoConfig(retries={"max_attempts": 3})
u = uvicorn.Config("app:main")
c = Config(".env")
e = Env()
x = c("NOT_A_STARLETTE_READ")
y = e.str("NOT_AN_ENVIRONS_READ")
"""
        }
    )
    assert data["config_reads"] == []
