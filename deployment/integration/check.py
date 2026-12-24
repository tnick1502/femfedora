"""Проверка двух вариантов Compose без запуска контейнеров и вывода реквизитов."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent


def check(directory, include_ring):
    for name in ("configure.py", "compose.yaml", "init.sql"):
        shutil.copyfile(ROOT / name, directory / name)

    def call(*args, ok=True, data=None):
        result = subprocess.run(
            args,
            cwd=directory,
            input=data,
            capture_output=True,
            check=False,
            env={**os.environ, "ML_RELEASE": "local-check"},
        )
        if (result.returncode == 0) != ok:
            raise RuntimeError(f"Ошибка проверки {args[0]}, код {result.returncode}")
        return result.stdout

    urls = [
        "--bff-url",
        "https://app.test",
        "--reasoning-url",
        "https://core.test/",
        "--emo-url",
        "https://emo.test:9443",
    ]
    if include_ring:
        urls.extend(["--ring-url", "https://ring.test"])
    generator = [sys.executable, "configure.py"]
    private = directory / "private"
    for bad in (
        "http://app.test",
        "https://test@host",
        "https://a/b",
        "https://a#f",
        "https://a?x",
        "https://a:111111",
        "https://a\nFLAG=1",
        "https://core.test",
    ):
        call(*generator, "--bff-url", bad, *urls[2:], ok=False)
        assert not private.exists()
    call(*generator, *urls)
    assert private.stat().st_mode & 0o777 == 0o700
    saved = {file: file.read_bytes() for file in private.iterdir()}
    assert len(saved) == 5 and all(f.stat().st_mode & 0o777 == 0o600 for f in saved)
    call(*generator, *urls, ok=False)
    assert all(f.read_bytes() == data for f, data in saved.items())

    compose = ["docker", "compose", "-f", "compose.yaml"]
    if include_ring:
        compose.extend(["--profile", "ring"])
    call(*compose, "config", "--quiet")
    config = json.loads(call(*compose, "config", "--format", "json"))
    services = config["services"]
    assert set(services) == {"pg", "reasoning", "emo", "retention"} | (
        {"ring"} if include_ring else set()
    )
    assert all(not service.get("ports") for service in services.values())
    assert all(network["internal"] for network in config["networks"].values())
    assert (
        set(services["pg"]["networks"])
        == set(services["retention"]["networks"])
        == {"database"}
    )
    for service in ("reasoning", "emo"):
        assert set(services[service]["networks"]) == {"backend", "database"}
    assert "$POSTGRES_PASSWORD" in services["pg"]["healthcheck"]["test"][1]
    # Контроль чтения сгенерированного app.env именно парсером Compose.
    (directory / "reader.yaml").write_text(
        "name: check-app\nservices:\n  app:\n    image: local-check\n    env_file: [./private/app.env]\n"
    )
    app = json.loads(
        call("docker", "compose", "-f", "reader.yaml", "config", "--format", "json")
    )["services"]["app"]["environment"]
    assert "ML_DATABASE_URL" not in app and not any("SUPABASE" in k for k in app)
    assert not app["ML_SYNTHETIC_USERS"] and not any(
        k.endswith("_DOCUMENT_ID") for k in app
    )
    assert all(app[k] in {"0", "false"} for k in app if k.endswith("_ENABLED"))
    assert app["EMO_CUTOVER"] == "0" and app["ML_LOCAL_STAGE"] == "false"
    assert (
        app["REASONING_URL"] == "https://core.test"
        and app["EMO_BASE_URL"] == "https://emo.test:9443"
    )
    call(
        "openssl",
        "pkey",
        "-check",
        "-noout",
        data=app["EMO_JWT_PRIVATE_KEY"].replace(r"\n", "\n").encode(),
    )
    pg = services["pg"]["environment"]
    core = services["reasoning"]["environment"]
    emo = services["emo"]["environment"]
    assert urlsplit(core["FEMCORE_DB"]).password == pg["REASONING_PASSWORD"]
    assert urlsplit(emo["DATABASE_URL"]).password == pg["EMO_PASSWORD"]
    assert len(set(pg.values())) == 3
    keys = json.loads(core["FEMCORE_API_KEYS"])
    assert len(keys) == 5
    for name in ("app", "preview", "admin", "events", "delete"):
        assert keys[app[f"REASONING_{name.upper()}_KEY"]] == [
            "*" if name == "admin" else name
        ]
    assert emo["PILOT_RELEASE"] == "2026-12-12.1" and emo["AI_MODE"] == "mock"
    assert emo["JWT_JWKS_URL"] == "https://app.test/api/internal/emo/jwks"
    assert emo["EMO_CONSENT_URL"] == "https://app.test/api/internal/emo/consent"
    for k in ("JWT_ISSUER", "JWT_AUDIENCE"):
        assert emo[k] == app["EMO_" + k]
    assert (
        emo["EMO_CONSENT_TOKEN"] == app["EMO_CONSENT_TOKEN"] != app["ML_WORKER_TOKEN"]
    )
    if include_ring:
        assert set(services["ring"]["networks"]) == {"backend"}
        assert (
            services["ring"]["environment"]["RING_HEALTH_API_KEY"]
            == app["RING_HEALTH_API_KEY"]
        )
    else:
        assert "RING_HEALTH_BASE_URL" not in app and "RING_HEALTH_API_KEY" not in app


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Запустите проверку без -O")
    for ring in (False, True):
        with tempfile.TemporaryDirectory(dir=ROOT, prefix=".check-") as temp:
            check(Path(temp), ring)
            print(
                "Compose, сети и параметры проверены", "с Ring" if ring else "без Ring"
            )
