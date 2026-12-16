"""Tests for config_reads extraction."""

from __future__ import annotations

import json
from pathlib import Path

from codefacts.cli import main


def test_env_vars_and_config_libraries(tmp_path: Path) -> None:
    app = tmp_path / "cfg"
    app.mkdir()
    (app / "settings.py").write_text(
        """import os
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
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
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


def test_direct_env_imports_and_mounted_files(tmp_path: Path) -> None:
    app = tmp_path / "app"
    app.mkdir()
    (app / "cfg.py").write_text(
        """from os import getenv, environ
from pathlib import Path
import pathlib
from pydantic import BaseSettings
from decouple import config as env_config

A = getenv("VAR_A")
B = environ["VAR_B"]
C = environ.get("VAR_C", "def_c")
D = env_config("DECOUPLE_VAR", default="x")
SECRET = Path("/run/secrets/db_password").read_text().strip()
CERT = pathlib.Path("/etc/ssl/cert.pem").read_text()

class V1Settings(BaseSettings):
    db_host: str = "localhost"
    class Config:
        env_prefix = "MYAPP_"
""",
        encoding="utf-8",
    )
    (app / "caller.py").write_text(
        """import requests
from app.cfg import A

def call() -> None:
    requests.post(f"{A}/v2/items")
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert by_var["VAR_A"]["required"] is False
    assert by_var["VAR_B"]["required"] is True
    assert by_var["VAR_C"]["default"] == "def_c"
    assert by_var["DECOUPLE_VAR"]["default"] == "x"
    assert by_var["/run/secrets/db_password"]["name"] == "SECRET"
    assert by_var["/etc/ssl/cert.pem"]["name"] == "CERT"
    assert "MYAPP_DB_HOST" in by_var
    assert any(c["base"] == "A" and c["path"] == "/v2/items" for c in data["outbound_calls"])


def test_comparison_env_and_secrets_path(tmp_path: Path) -> None:
    (tmp_path / "cfg.py").write_text(
        """import os
from pathlib import Path

IS_PROD = os.getenv("ENV") == "prod"
API_KEY = Path("/secrets/api_key").read_text()
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert by_var["ENV"]["name"] == "IS_PROD"
    assert by_var["/secrets/api_key"]["name"] == "API_KEY"


def test_environs_direct_call_and_pydantic_default_factory(tmp_path: Path) -> None:
    (tmp_path / "svc.py").write_text(
        """from environs import Env
from pydantic import Field
from pydantic_settings import BaseSettings

env = Env()
DIRECT = env("DIRECT_ENV_VAR")

class SvcSettings(BaseSettings):
    tags: list[str] = Field(default_factory=list)
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert by_var["DIRECT_ENV_VAR"]["name"] == "DIRECT"
    assert by_var["TAGS"]["required"] is False


def test_environ_guard_with_get_and_const_dict_key(tmp_path: Path) -> None:
    (tmp_path / "cfg.py").write_text(
        """import os

AUTH_KEY = "auth"
SECRETS = {AUTH_KEY: os.environ["API_SECRET"]}

if "FEATURE_FLAG" in os.environ:
    FLAG = os.environ.get("FEATURE_FLAG", "off")
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    reads = json.loads(out.read_text(encoding="utf-8"))["config_reads"]
    by_var = [c for c in reads if c["variable"] == "FEATURE_FLAG"]
    assert len(by_var) == 1
    assert by_var[0]["name"] == "FLAG"
    secret = [c for c in reads if c["variable"] == "API_SECRET"][0]
    assert secret["name"] == "SECRETS.auth"


def test_indirect_base_settings_and_non_literal_defaults(tmp_path: Path) -> None:
    (tmp_path / "base_cfg.py").write_text(
        "from pydantic_settings import BaseSettings\n"
        "\n"
        "class CommonSettings(BaseSettings):\n"
        "    service_name: str = 'billing'\n",
        encoding="utf-8",
    )
    (tmp_path / "app_cfg.py").write_text(
        "import os\n"
        "from pydantic_settings import SettingsConfigDict\n"
        "from base_cfg import CommonSettings\n"
        "\n"
        "def make_default() -> str:\n"
        "    return 'fallback'\n"
        "\n"
        "class AppSettings(CommonSettings):\n"
        "    model_config = SettingsConfigDict(env_prefix='APP_')\n"
        "    timeout: int = 30\n"
        "    dynamic_key: str = make_default()\n"
        "\n"
        "TOKEN = os.getenv('API_TOKEN', make_default())\n",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    reads = json.loads(out.read_text(encoding="utf-8"))["config_reads"]
    by_var = {c["variable"]: c for c in reads}
    assert by_var["SERVICE_NAME"]["name"] == "service_name"
    assert by_var["SERVICE_NAME"]["default"] == "billing"
    assert by_var["APP_TIMEOUT"]["default"] == "30"
    assert by_var["APP_DYNAMIC_KEY"]["default"] == ""
    assert by_var["API_TOKEN"]["name"] == "TOKEN"
    assert by_var["API_TOKEN"]["default"] == ""


def test_unrelated_config_and_env_classes_without_import_are_ignored(tmp_path: Path) -> None:
    (tmp_path / "other.py").write_text(
        """from botocore.config import Config as BotoConfig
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
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    reads = json.loads(out.read_text(encoding="utf-8"))["config_reads"]
    assert reads == []
