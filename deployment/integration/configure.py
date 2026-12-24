"""Создание нового закрытого окружения для серверного пилота. Только стандартная библиотека."""

import argparse
import ipaddress
import json
import os
import re
import secrets
import subprocess
from pathlib import Path
from urllib.parse import urlsplit


def origin(raw):
    """Проверить HTTPS origin до записи значений в compose env."""
    invalid = argparse.ArgumentTypeError(
        "Нужен HTTPS origin без пути, учётных данных и параметров"
    )
    if not raw.isascii() or re.search(r"[\s\x00-\x1f\x7f?#@]", raw):
        raise invalid
    try:
        parts = urlsplit(raw)
        host = parts.hostname
        port = parts.port
    except ValueError:
        raise invalid from None
    if parts.scheme != "https" or not host or parts.path not in ("", "/") or port == 0:
        raise invalid
    if ":" in host:
        if "%" in host:
            raise invalid
        ipaddress.IPv6Address(host)
        host = f"[{host}]"
    elif len(host) > 253 or not all(
        re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
        for label in host.split(".")
    ):
        raise invalid
    authority = host if port is None else f"{host}:{port}"
    if parts.netloc.lower() != authority:
        raise invalid
    return "https://" + authority


def key():
    return secrets.token_hex(32)


def create():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bff", "reasoning", "emo", "ring"):
        parser.add_argument(f"--{name}-url", type=origin, required=name != "ring")
    args = parser.parse_args()
    hosts = [args.bff_url, args.reasoning_url, args.emo_url, args.ring_url]
    if len(set(hosts)) != len(hosts):
        parser.error("Нужен отдельный origin для каждой службы")
    os.umask(0o077)
    private = Path(__file__).resolve().parent / "private"
    if os.path.lexists(private):
        parser.error(
            "Каталог private уже существует. Существующие параметры сохранены."
        )
    pem = subprocess.check_output(
        [
            "openssl",
            "genpkey",
            "-quiet",
            "-algorithm",
            "RSA",
            "-pkeyopt",
            "rsa_keygen_bits:3072",
        ],
        text=True,
    )
    db_core, db_emo, ring, consent = key(), key(), key(), key()
    scopes = {name: key() for name in ("app", "preview", "events", "admin", "delete")}
    rights = {
        value: ["*" if name == "admin" else name] for name, value in scopes.items()
    }
    issuer, audience = args.bff_url, "emo-core"

    files = {
        "pg.env": {
            "POSTGRES_PASSWORD": key(),
            "REASONING_PASSWORD": db_core,
            "EMO_PASSWORD": db_emo,
        },
        "reasoning.env": {
            "FEMCORE_DB": f"postgresql://reasoning:{db_core}@pg/reasoning",
            "FEMCORE_API_KEYS": "'" + json.dumps(rights, separators=(",", ":")) + "'",
            "FEMCORE_MIGRATE": "check",
        },
        "emo.env": {
            "DATABASE_URL": f"postgresql+asyncpg://emo:{db_emo}@pg/emo",
            "APP_ENV": "test",
            "PILOT_RELEASE": "2026-12-12.1",
            "AI_MODE": "mock",
            "EXTERNAL_AI_ALLOWED": "false",
            "PROMPT_TRACE_ENABLED": "false",
            "PROACTIVE_WORKER_ENABLED": "false",
            "VOICE_ENABLED": "false",
            "DEMO_AUTH_ENABLED": "false",
            "DB_POOL_SIZE": 3,
            "DB_MAX_OVERFLOW": 2,
            "JWT_ISSUER": issuer,
            "JWT_AUDIENCE": audience,
            "JWT_JWKS_URL": args.bff_url + "/api/internal/emo/jwks",
            "EMO_CONSENT_URL": args.bff_url + "/api/internal/emo/consent",
            "EMO_CONSENT_TOKEN": consent,
        },
        "ring.env": {
            "RING_HEALTH_DEPLOYMENT": "production",
            "RING_HEALTH_API_KEY": ring,
        },
        "app.env": {
            "ML_LOCAL_STAGE": "false",
            "ML_SYNTHETIC_USERS": "",
            "ML_WORKER_TOKEN": key(),
            "REASONING_ENABLED": "false",
            "REASONING_URL": args.reasoning_url,
            **{
                f"REASONING_{name.upper()}_KEY": value for name, value in scopes.items()
            },
            "EMO_BASE_URL": args.emo_url,
            "EMO_JWT_KID": "app-" + secrets.token_hex(12),
            "EMO_JWT_PRIVATE_KEY": pem.strip().replace("\n", r"\n"),
            "EMO_JWT_ISSUER": issuer,
            "EMO_JWT_AUDIENCE": audience,
            "EMO_CONSENT_TOKEN": consent,
            "EMO_CUTOVER": "0",
            "EMO_CHAT_ENABLED": 0,
            "EMO_SCALES_ENABLED": 0,
            "EMO_VOICE_ENABLED": 0,
            "ML_EMO_NOTIFY_AFTER": "",
            "ML_RING_NOTIFY_AFTER": "",
            **(
                {"RING_HEALTH_BASE_URL": args.ring_url, "RING_HEALTH_API_KEY": ring}
                if args.ring_url
                else {}
            ),
            "ML_RING_IMPORT_ENABLED": "false",
            "ML_RING_DISPLAY_ENABLED": "false",
            "ML_RING_MANUAL_ENABLED": "false",
            "ML_RING_ANALYZE_ENABLED": "false",
        },
    }
    private.mkdir(mode=0o700)
    for name, values in files.items():
        with (private / name).open("x", encoding="utf-8") as stream:
            for field, value in values.items():
                stream.write(f"{field}={value}\n")
    print(
        "Подготовлены файлы private/. Доступ к приложению закрыт, реквизиты Supabase не записаны."
    )


if __name__ == "__main__":
    create()
