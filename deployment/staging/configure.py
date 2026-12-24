"""Однократная генерация изолированных стендовых паролей. Не использует секреты приложения."""

import json
import os
import secrets
from pathlib import Path
from subprocess import check_output
from uuid import uuid4

os.umask(0o077)


def key():
    return secrets.token_hex(32)


def write(name, values):
    with Path(name).open("x") as f:
        for k, v in values.items():
            f.write(f"{k}={v}\n")


roles = {
    name: key()
    for name in [
        "reasoning",
        "emo",
        "integration",
        "test_ring",
        "test_reasoning",
        "test_emo",
    ]
}
write(
    "pg.env",
    {"POSTGRES_PASSWORD": key(), **{f"PASSWORD_{k}": v for k, v in roles.items()}},
)
keys = {scope: key() for scope in ("app", "preview", "events", "admin", "delete")}
scopes = {v: ["*" if k == "admin" else k] for k, v in keys.items()}
write(
    "reasoning.env",
    {
        "FEMCORE_DB": f"postgresql://reasoning:{roles['reasoning']}@pg/reasoning",
        "FEMCORE_API_KEYS": "'" + json.dumps(scopes) + "'",
        "FEMCORE_MIGRATE": "check",
    },
)
ring = key()
write("ring.env", {"RING_HEALTH_DEPLOYMENT": "production", "RING_HEALTH_API_KEY": ring})
consent = key()
write(
    "emo.env",
    {
        "DATABASE_URL": f"postgresql+asyncpg://emo:{roles['emo']}@pg/emo",
        "APP_ENV": "test",
        "PILOT_RELEASE": "2026-12-12.1",
        "AI_MODE": "mock",
        "EXTERNAL_AI_ALLOWED": "false",
        "PROMPT_TRACE_ENABLED": "false",
        "PROACTIVE_WORKER_ENABLED": "false",
        "DB_POOL_SIZE": 3,
        "DB_MAX_OVERFLOW": 2,
        "CHAT_CONCURRENCY": 2,
        "JWT_ISSUER": "fem-stage",
        "JWT_AUDIENCE": "emo-core",
        "JWT_JWKS_URL": "http://bff:3001/api/internal/emo/jwks",
        "EMO_CONSENT_URL": "http://bff:3001/api/internal/emo/consent",
        "EMO_CONSENT_TOKEN": consent,
    },
)
uid = str(uuid4())
pem = check_output(
    [
        "/usr/bin/openssl",
        "genpkey",
        "-quiet",
        "-algorithm",
        "RSA",
        "-pkeyopt",
        "rsa_keygen_bits:3072",
    ],
    text=True,
)
write(
    "bff.env",
    {
        "EMO_JWT_KID": "stage-" + key()[:16],
        "EMO_JWT_PRIVATE_KEY": pem.strip().replace("\n", r"\n"),
        "EMO_CUTOVER": "pilot",
        "EMO_CHAT_ENABLED": 1,
        "EMO_SCALES_ENABLED": 1,
        "EMO_AI_DOCUMENT_ID": uuid4(),
        "EMO_SCREENING_DOCUMENT_ID": uuid4(),
        "EMO_AUDIO_DOCUMENT_ID": uuid4(),
        "ML_SYNTHETIC_USERS": uid,
        "EMO_TEST_USER_ID": uid,
        **{f"REASONING_{k.upper()}_KEY": v for k, v in keys.items()},
        "REASONING_URL": "http://127.0.0.1:18780",
        "RING_HEALTH_BASE_URL": "http://127.0.0.1:18790",
        "RING_HEALTH_API_KEY": ring,
        "EMO_CONSENT_TOKEN": consent,
        "EMO_BASE_URL": "http://127.0.0.1:18781",
        "EMO_JWT_ISSUER": "fem-stage",
        "EMO_JWT_AUDIENCE": "emo-core",
    },
)
for k in ("integration", "test_ring", "test_reasoning", "test_emo"):
    write(
        k + ".env",
        {"ML_DATABASE_URL": f"postgresql://{k}:{roles[k]}@127.0.0.1:18543/{k}"},
    )

write(
    "stage.env",
    {
        "ML_DATABASE_URL": f"postgresql://integration:{roles['integration']}@pg:5432/integration",
        "ML_LOCAL_STAGE": "true",
        "ML_RING_MANUAL_ENABLED": "true",
        "ML_RING_ANALYZE_ENABLED": "true",
        "ML_RING_DISPLAY_ENABLED": "true",
        "REASONING_ENABLED": "true",
        "REASONING_URL": "http://reasoning:8000",
        "EMO_BASE_URL": "http://emo:8000",
        "RING_HEALTH_BASE_URL": "http://ring:8790",
    },
)
