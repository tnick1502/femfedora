"""Мини-консилиум поверх готового контекста недели. Сырые факты не читает.

Промпт — от стабильного к изменчивому, чтобы у провайдера работал кэш префикса:
  [правила]  одинаковы для всех пациенток
  [контекст] одинаков для всех ролей, пока не пришёл новый факт или новый день
  [что изменилось + роль + задача/вопрос]
Ответ роли переиспользуется по ключу (context_hash, task, role, PROMPT_VERSION, question).
"""

from __future__ import annotations

import json
import urllib.request
from typing import Protocol

PROMPT_VERSION = "consilium-v1"
SYSTEM_RULES = """Ты участник консилиума по ведению беременности. Опирайся только на контекст ниже.
Каждое утверждение о пациентке подкрепляй ссылкой [o:id] или [kb:id@vN]. Не ставь диагноз и не назначай лечение:
формулируй, что обсудить с врачом. Тревожные сигналы не смягчай. Если данных не хватает — так и скажи."""
ROLES = {
    "obstetrician": "Роль: акушер-гинеколог. Оцени, что есть и чего нет на этой неделе, просрочки и риски недели.",
    "therapist": "Роль: терапевт. Оцени давление, вес, анализы и самочувствие.",
    "summarizer": "Роль: секретарь. Сведи мнения в короткое резюме для пациентки простым языком: что сделать на этой неделе.",
}


class LLM(Protocol):
    def complete(self, blocks: list[dict]) -> str: ...


def changed_sections(ctx: dict, last_hashes: dict | None) -> list[str] | None:
    if last_hashes is None:
        return None
    return [k for k, h in ctx["section_hashes"].items() if last_hashes.get(k) != h]


def build_blocks(ctx: dict, role: str, task: str, question: str | None = None, last_hashes: dict | None = None,
                 opinions: dict | None = None) -> list[dict]:
    changed = changed_sections(ctx, last_hashes)
    head = ("Первый консилиум по этой беременности." if changed is None else
            "Изменилось с прошлого раза: " + (", ".join(changed) if changed else "ничего"))
    tail = f"{head}\n\n{ROLES[role]}\nЗадача: {task}." + (f"\nВопрос: {question}" if question else "")
    if opinions:
        tail += "\n\nМнения участников:\n" + "\n".join(f"[{r}] {t}" for r, t in opinions.items())
    return [{"role": "system", "text": SYSTEM_RULES, "cache": True},
            {"role": "user", "text": ctx["context_md"], "cache": True},
            {"role": "user", "text": tail, "cache": False}]


def run(ctx: dict, llm: LLM, *, task: str = "обзор недели", roles=("obstetrician", "therapist", "summarizer"),
        question: str | None = None, last_hashes: dict | None = None, cache: dict | None = None) -> dict:
    """Роли по очереди; последняя роль (summarizer) видит мнения остальных.
    cache — любой dict-подобный объект (dict, shelve, Redis-обёртка): одинаковый контекст -> LLM не вызывается."""
    cache = {} if cache is None else cache
    outputs, reused = {}, []
    for role in roles:
        key = json.dumps([ctx["context_hash"], task, role, PROMPT_VERSION, question], ensure_ascii=False)
        if key in cache:
            outputs[role] = cache[key]
            reused.append(role)
            continue
        opinions = dict(outputs) if role == "summarizer" else None
        outputs[role] = cache[key] = llm.complete(build_blocks(ctx, role, task, question, last_hashes, opinions))
    return {"context_hash": ctx["context_hash"], "section_hashes": ctx["section_hashes"],
            "outputs": outputs, "reused": reused}


class OpenAICompatible:
    """Любой сервер с /v1/chat/completions: OpenAI, vLLM, Ollama, LM Studio, YandexGPT/GigaChat через прокси.
    Блоки с cache=True идут первыми и не меняются — серверы с prefix caching переиспользуют их сами."""

    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout: float = 120,
                 temperature: float = 0.2):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.api_key, self.timeout, self.temperature = model, api_key, timeout, temperature

    def complete(self, blocks: list[dict]) -> str:
        body = {"model": self.model, "temperature": self.temperature,
                "messages": [{"role": b["role"], "content": b["text"]} for b in blocks]}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read())["choices"][0]["message"]["content"]
