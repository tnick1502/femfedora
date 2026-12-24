from pathlib import Path

import yaml

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "policies"


def policy(settings, name):
    """Читает YAML-политику из policy_dir либо встроенного каталога; ошибки чтения не подавляет."""
    directory = Path(settings.policy_dir) if settings.policy_dir else DEFAULT_DIR
    return yaml.safe_load((directory / name).read_text())


def require_approved_safety(settings):
    """Запрещает запуск API и worker в production без утверждённой политики безопасности."""
    if settings.app_env != "production":
        return
    safety = policy(settings, "safety_rules.yaml")
    if not (
        safety.get("clinical_review_status") == "approved"
        and safety.get("reviewed_by")
        and safety.get("approval_reference")
    ):
        raise ValueError(
            "Production requires a documented approval of safety templates and routing policy"
        )
