import pytest

from tests.conftest import ExtractFn


def test_os_env_reads_writes_and_wrapper(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg/settings.py": """import os

os.environ["WRITE_ONLY"] = "1"
dyn = "FOO"
_ = os.environ[dyn]

def get_bool_from_env(name: str, default: bool) -> bool:
    return os.environ.get(name, str(default)).lower() == "true"

DEBUG = get_bool_from_env("DEBUG", True)
PORT = int(os.getenv("PORT", "8080"))
if "FEATURE_X" in os.environ:
    pass
"""
        }
    )
    vars_found = {c["variable"]: c for c in data["config_reads"]}
    assert "WRITE_ONLY" not in vars_found
    assert "dyn" not in vars_found
    assert "DEBUG" in vars_found
    assert vars_found["PORT"]["name"] == "PORT"
    assert "FEATURE_X" in vars_found


def test_config_library_readers(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg/settings.py": """from starlette.config import Config
from environs import Env
import dj_database_url

cfg = Config(".env")
SECRET = cfg("SECRET_KEY")

env = Env()
TIMEOUT = env.int("TIMEOUT", default=30)

DATABASES = {
    "default": dj_database_url.config(env="DATABASE_URL", default="postgres://localhost/db")
}
"""
        }
    )
    vars_found = {c["variable"]: c for c in data["config_reads"]}
    assert vars_found["SECRET_KEY"]["required"] is True
    assert vars_found["TIMEOUT"]["default"] == "30"
    assert vars_found["DATABASE_URL"]["name"] == "DATABASES.default"


def test_mounted_secret_open_and_pydantic_prefix(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg/settings.py": """from pydantic_settings import BaseSettings, SettingsConfigDict

with open("/run/secrets/db_password") as f:
    DB_PASS = f.read()

class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="APP_")
    host: str = "0.0.0.0"
"""
        }
    )
    vars_found = {c["variable"]: c for c in data["config_reads"]}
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
            "svc.py": """from pydantic import Field
from pydantic_settings import BaseSettings

class SvcSettings(BaseSettings):
    tags: list[str] = Field(default_factory=list)
"""
        }
    )
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert by_var["TAGS"]["required"] is False


def test_environ_in_guard_dedup(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg.py": """import os
if "FEATURE_FLAG" in os.environ:
    FLAG = os.environ.get("FEATURE_FLAG", "off")
"""
        }
    )
    by_var = [c for c in data["config_reads"] if c["variable"] == "FEATURE_FLAG"]
    assert len(by_var) == 1
    assert by_var[0]["name"] == "FLAG"


def test_const_dict_key_name(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg.py": (
                'import os\nAUTH_KEY = "auth"\nSECRETS = {AUTH_KEY: os.environ["API_SECRET"]}\n'
            )
        }
    )
    secret = [c for c in data["config_reads"] if c["variable"] == "API_SECRET"][0]
    assert secret["name"] == "SECRETS.auth"


def test_inherited_base_settings(extract: ExtractFn) -> None:
    data = extract(
        {
            "base_cfg.py": """from pydantic_settings import BaseSettings

class CommonSettings(BaseSettings):
    service_name: str = "billing"
""",
            "app_cfg.py": """from pydantic_settings import SettingsConfigDict
from base_cfg import CommonSettings

class AppSettings(CommonSettings):
    model_config = SettingsConfigDict(env_prefix="APP_")
    timeout: int = 30
""",
        }
    )
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert by_var["SERVICE_NAME"]["name"] == "service_name"
    assert by_var["SERVICE_NAME"]["default"] == "billing"
    assert by_var["APP_TIMEOUT"]["default"] == "30"


def test_non_literal_defaults_empty(extract: ExtractFn) -> None:
    data = extract(
        {
            "app_cfg.py": """import os
from pydantic_settings import BaseSettings, SettingsConfigDict

def make_default() -> str:
    return "fallback"

class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="APP_")
    dynamic_key: str = make_default()

TOKEN = os.getenv("API_TOKEN", make_default())
"""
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


def test_os_env_kwargs_constants_and_pop(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg.py": """import os

KEY = "MY_API_KEY"
A = os.getenv(key="KW_VAR", default="1")
B = os.getenv(KEY)
C = os.environ[KEY]
D = os.environ.pop("POP_VAR", None)
"""
        }
    )
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert by_var["KW_VAR"]["default"] == "1"
    assert by_var["MY_API_KEY"]["name"] in ("B", "C")
    assert by_var["POP_VAR"]["name"] == "D"


def test_django_environ_methods_and_isolation(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg.py": """import environ

env = environ.Env()
SECRET = env("SECRET_KEY")
DEBUG = env.bool("DEBUG", default=False)
DATABASES = {"default": env.db()}
CACHES = {"default": env.cache("CUSTOM_CACHE_URL")}
""",
            "non_environ.py": """from os import environ

class Env:
    def bool(self, key: str) -> bool:
        return False

e = Env()
x = e.bool("NOT_DJANGO_ENVIRON")
""",
        }
    )
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert by_var["SECRET_KEY"]["required"] is True
    assert by_var["DEBUG"]["default"] == "False"
    assert by_var["DATABASE_URL"]["name"] == "DATABASES.default"
    assert by_var["CUSTOM_CACHE_URL"]["name"] == "CACHES.default"
    assert "NOT_DJANGO_ENVIRON" not in by_var


def test_environ_in_guard_with_getenv_dedup(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg.py": """import os
if "FEATURE_Y" in os.environ:
    FLAG_Y = os.getenv("FEATURE_Y", "off")
"""
        }
    )
    by_var = [c for c in data["config_reads"] if c["variable"] == "FEATURE_Y"]
    assert len(by_var) == 1
    assert by_var[0]["name"] == "FLAG_Y"


def test_non_in_environ_comparison_ignored(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg.py": """import os
IS_EQ = "NOT_IN_OP" == os.environ
"""
        }
    )
    assert not any(c["variable"] == "NOT_IN_OP" for c in data["config_reads"])


def test_environs_and_decouple_keyword_args(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg.py": """from decouple import config
from environs import Env

env = Env()
A = env(var="ENVIRONS_VAR", default="a")
B = env(name="ENVIRONS_NAME")
C = config(option="DECOUPLE_OPT", default="c")
"""
        }
    )
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert by_var["ENVIRONS_VAR"]["default"] == "a"
    assert by_var["ENVIRONS_NAME"]["required"] is True
    assert by_var["DECOUPLE_OPT"]["default"] == "c"


def test_env_wrapper_defaults(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg.py": """import os

def get_bool_env(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).lower() == "true"

def get_opt_env(name: str) -> str | None:
    return os.getenv(name)

def get_req_env(name: str) -> str:
    return os.environ[name]

FLAG = get_bool_env("FEATURE_FLAG")
OPT = get_opt_env("OPT_VAR")
REQ = get_req_env("REQ_VAR")
"""
        }
    )
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert by_var["FEATURE_FLAG"]["required"] is False
    assert by_var["FEATURE_FLAG"]["default"] == "False"
    assert by_var["OPT_VAR"]["required"] is False
    assert by_var["REQ_VAR"]["required"] is True


def test_environs_does_not_pollute_other_calls(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg.py": """import logging
from environs import Env

env = Env()
logger = logging.getLogger(__name__)
TIMEOUT = env.int("TIMEOUT", default=10)
""",
            "caller.py": """import requests
from cfg import logger

def send() -> None:
    requests.get(f"{logger}/health")
""",
        }
    )
    assert [c["variable"] for c in data["config_reads"]] == ["TIMEOUT"]
    assert data["outbound_calls"][0]["base"] == ""


def test_dynamic_config_keys_emit_unresolved(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg.py": """import os

def get_env(name: str) -> str | None:
    return os.getenv(name)

def read_dynamic(keys: list[str], idx: int) -> None:
    _ = os.getenv(keys[0])
    _ = os.environ[f"PREFIX_{idx}"]
    _ = get_env("STATIC_OK")
"""
        }
    )
    assert [c["variable"] for c in data["config_reads"]] == ["STATIC_OK"]
    cfg_unres = [u for u in data["unresolved"] if u["kind"] == "config_read"]
    assert [u["line"] for u in cfg_unres] == [7, 8]


def test_aliased_os_env_and_mounted_secret_const(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg.py": """import os as _os

ALIASED_A = _os.getenv("ALIASED_A")
ALIASED_B = _os.environ["ALIASED_B"]
SECRET_PATH = "/run/secrets/db_password"
STATIC_SECRET = open(SECRET_PATH).read()

def load_dyn(name: str) -> str:
    return open(f"/run/secrets/{name}").read()
"""
        }
    )
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert "ALIASED_A" in by_var
    assert by_var["ALIASED_B"]["required"] is True
    assert "/run/secrets/db_password" in by_var
    assert any(u["kind"] == "config_read" and u["line"] == 9 for u in data["unresolved"])


def test_pydantic_classvar_and_inherited_prefix(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg.py": """from typing import ClassVar
from pydantic_settings import BaseSettings, SettingsConfigDict

class BaseCfg(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="APP_")
    VERSION: ClassVar[str] = "1"

class ChildCfg(BaseCfg):
    port: int = 8080
"""
        }
    )
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert "VERSION" not in by_var
    assert "APP_PORT" in by_var


def test_aliased_config_library_imports(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg.py": """import decouple as dec
from decouple import AutoConfig
import environs as ev
import dj_database_url as ddu

ac = AutoConfig()
T1 = ac("AUTO_VAR")
T2 = dec.config("DEC_ALIASED")
e = ev.Env()
T3 = e.str("EV_ALIASED")
DB = ddu.config(env="DDU_ALIASED")
"""
        }
    )
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert {"AUTO_VAR", "DEC_ALIASED", "EV_ALIASED", "DDU_ALIASED"}.issubset(by_var)


def test_pydantic_alias_choices(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg.py": """from pydantic_settings import BaseSettings as BS
from pydantic import Field, AliasChoices

class Cfg(BS):
    secret: str = Field(validation_alias=AliasChoices("SEC_1", "SEC_2"))
"""
        }
    )
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert "SEC_1" in by_var
    assert "SEC_2" in by_var


def test_multiarg_call_preserves_var_name(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg.py": """import os

client = HttpClient(os.getenv("URL_1"), os.getenv("URL_2"))
"""
        }
    )
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert by_var["URL_1"]["name"] == "URL_1"
    assert by_var["URL_2"]["name"] == "URL_2"


def test_cross_file_config_clients(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg_base.py": """from environs import Env
from starlette.config import Config

env = Env()
config = Config(".env")
""",
            "app.py": """from pathlib import Path
import requests
from cfg_base import env, config

A = env.str("CROSS_ENV_VAR")
B = config("CROSS_CFG_VAR")
SECRET = (Path("/etc/app") / "secret.txt").read_text()

def ping() -> None:
    requests.get(f"{A}/ping")
""",
        }
    )
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert by_var["CROSS_ENV_VAR"]["name"] == "A"
    assert by_var["CROSS_CFG_VAR"]["name"] == "B"
    assert by_var["/etc/app/secret.txt"]["name"] == "SECRET"
    assert any(c["base"] == "A" and c["path"] == "/ping" for c in data["outbound_calls"])


def test_local_var_and_reassigned_env_keys(extract: ExtractFn) -> None:
    data = extract(
        {
            "app.py": """import os
from pathlib import Path

def load(flag: bool, dyn: str) -> str | None:
    k = "LOCAL_KEY_VAR"
    v = os.getenv(k)
    _ = Path("/etc/app") / dyn
    amb = "A_VAR"
    if flag:
        amb = "B_VAR"
    return os.getenv(amb) or v
""",
        }
    )
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert by_var["LOCAL_KEY_VAR"]["name"] == "v"
    cfg_unres = [u for u in data["unresolved"] if u["kind"] == "config_read"]
    assert len(cfg_unres) == 2


def test_mounted_path_joins_and_bare_dirs(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg.py": """from pathlib import Path

A = (Path("/run/secrets") / "db_password").read_text()
B = Path("/run/secrets").joinpath("api_key").read_text()
EXISTS = Path("/etc").exists()
DIR_ONLY = Path("/run/secrets/").is_dir()

def load(name: str) -> str:
    return Path("/run/secrets").joinpath(name).read_text()
"""
        }
    )
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert set(by_var) == {"/run/secrets/db_password", "/run/secrets/api_key"}
    assert by_var["/run/secrets/db_password"]["name"] == "A"
    assert by_var["/run/secrets/api_key"]["name"] == "B"
    assert "/run/secrets/" not in by_var
    assert len([u for u in data["unresolved"] if u["kind"] == "config_read"]) == 1


def test_method_env_wrapper_name_collision(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg.py": """import os

def get_env(key: str, default: str = "") -> str:
    return os.getenv(key, default)

class Reader:
    def get_env(self, dyn_key: str) -> str:
        return os.getenv(dyn_key, "")
"""
        }
    )
    assert any(u["kind"] == "config_read" and u["line"] == 8 for u in data["unresolved"])


def test_pydantic_annotated_field_aliases(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg.py": """from typing import Annotated
from pydantic import Field
from pydantic_settings import BaseSettings

class Cfg(BaseSettings):
    token: Annotated[str, Field(alias="API_TOKEN_ANN")]
    opt: Annotated[str, Field(default="abc", validation_alias="OPT_ANN")]
""",
        }
    )
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert by_var["API_TOKEN_ANN"]["required"] is True
    assert by_var["OPT_ANN"]["required"] is False
    assert by_var["OPT_ANN"]["default"] == "abc"


def test_getenv_or_fallback_default(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg.py": """import os

FALLBACK = os.getenv("FALLBACK_VAR") or "default_fb"
""",
        }
    )
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert by_var["FALLBACK_VAR"]["default"] == "default_fb"
