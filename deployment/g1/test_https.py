"""Приёмка закрытого G1 на выделенной паре вымышленных профилей.

APP_LOGIN и APP_PASSWORD передаются через окружение. Запуск из корня проекта
    python3 deployment/g1/test_https.py https://HOST/g1/ --scenario 32
Для нового прогона выберите другую пару (1–32). По умолчанию тест отмечает
исход. --no-outcome оставляет возможность подтвердить дату повторно.
--deepseek отдельно проверяет объяснение срока, передавая только поколение.
Тест проверяет права доступа к настройкам без выдачи пароля или отзыва логина leo.
В ответах, включая ошибки, ничего не печатаем из содержимого HTTP.
"""

import argparse
import http.client
import json
import os
import ssl
import sys
import time
from datetime import date, datetime
from urllib.parse import urlsplit
from uuid import uuid4

REASONING = "/api/ml/reasoning"
CONSENT = "/api/ml/consent"
SCALES = "/api/emo/scales"
COLLEAGUE = "/api/colleague"
SCOPES = {"anya": "reasoning", "katya": "emo"}


class CheckFailed(Exception):
    pass


def check(ok, message):
    if not ok:
        raise CheckFailed(message)


class Gateway:
    def __init__(self, base, scenario):
        parsed = urlsplit(base)
        check(parsed.scheme == "https" and parsed.hostname and not parsed.username
              and not parsed.password and not parsed.query and not parsed.fragment,
              "Нужен HTTPS-адрес G1 без реквизитов и параметров")
        self.host, self.port = parsed.hostname, parsed.port
        self.prefix = parsed.path.rstrip("/")
        self.origin = f"https://{parsed.netloc}"
        self.context = ssl.create_default_context()
        self.scenario = scenario
        self.session = {}
        self.grants = set()

    def call(self, path, body=None, status=200, *, session=None, owner=None):
        current = self.session if session is None else session
        method = "GET" if body is None else "PUT" if path == CONSENT else "POST"
        headers = {"Content-Type": "application/json", "Origin": self.origin}
        if current:
            headers["Authorization"] = "Bearer " + current["accessToken"]
            headers["X-ML-Expected-User"] = owner or current["userId"]
        conn = http.client.HTTPSConnection(self.host, self.port, context=self.context, timeout=40)
        try:
            conn.request(method, self.prefix + path, None if body is None else json.dumps(body), headers)
            response = conn.getresponse()
            check(response.status == status, f"{method} {path}, ожидался HTTP {status}, получен {response.status}")
            check("no-store" in response.getheader("Cache-Control", ""), f"{path}, разрешено кэширование")
            data = json.loads(response.read(1024 * 1024))
            check(isinstance(data, dict), f"{path}, ожидался объект JSON")
            if status >= 400:
                check(set(data) == {"error"}, f"{path}, лишние поля в отказе")
            return data
        finally:
            conn.close()

    def switch(self, profile):
        previous = self.session
        body = {"profile": profile, "scenario": self.scenario}
        if previous:
            self.session = self.call("/api/switch", body)
            self.call(CONSENT, status=401, session=previous)
            self.call(CONSENT, status=409, owner=previous["userId"])
            check(all(self.session[k] == previous[k] for k in ("owner", "operator", "expires")),
                  "Смена профиля изменила права или время сессии")
        else:
            check(os.getenv("APP_LOGIN") and os.getenv("APP_PASSWORD"), "Не заданы APP_LOGIN и APP_PASSWORD")
            self.session = self.call("/api/session", {**body, "login": os.environ["APP_LOGIN"],
                                                       "password": os.environ["APP_PASSWORD"]})
        check(all(self.session[k] == v for k, v in body.items()), "Не совпала пара профилей")
        check(self.session["userId"] != previous.get("userId"), "Не сменился владелец")
        if profile == "katya":
            self.call(REASONING, status=404)
        else:
            self.call(SCALES, {"action": "list", "code": "PHQ9"}, 404)

    def permission(self):
        rows = self.call(CONSENT)["consents"]
        check(len(rows) == 1 and rows[0]["scope"] == SCOPES[self.session["profile"]],
              "Получено разрешение другого профиля")
        return rows[0]

    def change(self, granted):
        profile = self.session["profile"]
        current = self.permission()
        check(current["granted"] is not granted, "Сценарий уже занят или разрешение изменилось")
        body = {"scope": current["scope"], "granted": granted, "expectedRevision": current["revision"]}
        if granted:
            self.grants.add(profile)
        updated = self.call(CONSENT, body)["consents"][0]
        check(updated["granted"] is granted and updated["revision"] != current["revision"],
              "Не обновилась ревизия согласия")
        self.call(CONSENT, {**body, "granted": not granted}, 409)
        check(self.permission() == updated, "Устаревший запрос изменил согласие")
        if not granted:
            self.grants.discard(profile)

    def cleanup(self):
        if not self.session:
            return
        failed = False
        for profile in tuple(self.grants):
            try:
                if self.session.get("profile") != profile:
                    self.switch(profile)
                if self.permission()["granted"]:
                    self.change(False)
            except Exception:  # noqa: BLE001 - продолжить отзыв в другом профиле
                failed = True
        old = self.session
        self.call("/api/logout", {})
        self.call(CONSENT, status=401, session=old)
        check(not failed, "Не подтверждён отзыв разрешений после ошибки")


def hidden(data):
    check(data["clinical"] is False and data["calendar"] == "suppressed"
          and all(data.get(k) is None for k in ("gaDays", "week", "dating", "timeline")),
          "В скрытом календаре виден срок или таймлайн")


def activate(api, old_token=None):
    before = api.call(REASONING)
    hidden(before)
    check(before.get("activation"), "Недоступно подтверждение даты. Выберите свежий сценарий")
    activation = before["activation"]
    action = {"action": "activate", "token": activation["token"], "confirm": True}
    api.call(REASONING, {**action, "confirm": False}, 422)
    if old_token:
        api.call(REASONING, {**action, "token": old_token}, 409)
    saved = api.call(REASONING, action, 202)
    check(saved["clinical"] is False and saved["calendar"]["status"] == "pending",
          "Не подтверждён пересчёт")
    for _ in range(45):
        value = api.call(REASONING)
        check(value["clinical"] is False and value["assessment"] == "unavailable",
              "Клиническая оценка не должна включаться в G1")
        if value["calendar"] == "preview":
            break
        check(not value.get("week") and not value.get("timeline"), "Виден непроверенный календарь")
        time.sleep(1.5)
    else:
        raise CheckFailed("Не дождались пересчёта календаря")
    days = (date.fromisoformat(value["asOf"]) - date.fromisoformat(activation["lmp"])).days
    check(value["gaDays"] == days and value["week"]["label"] == f"{days // 7}+{days % 7}",
          "Срок не соответствует подтверждённой дате")
    dating = value["dating"]
    check(dating["method"] == "lmp" and dating["confidence"] == "low" and dating["conflicts"] == [],
          "Неверная датировка для единственной даты менструации")
    statuses = {"present", "missing", "planned", "overdue", "missed_window", "declined", "deferred", "needs_info"}
    # У Ани есть только дата. Без подтверждённого врачом episode.profile
    # ядро не назначает по умолчанию календарь нормальной одноплодной беременности.
    rows = value["timeline"]
    check(isinstance(rows, list) and all(row["id"] and row["status"] in statuses for row in rows),
          "Неверная структура календаря или недопустимый статус")
    print(f"INFO  Число доступных позиций календаря — {len(rows)}")
    return activation["token"], value["generation"]


def start(api, code):
    catalog = api.call(SCALES, {"action": "list", "code": code})
    check(not catalog["readOnly"] and len(catalog["forms"]) == 1, f"{code}, нет активной формы")
    form = catalog["forms"][0]
    body = {"action": "start", "code": code, "questionnaireId": form["id"],
            "clientRequestId": catalog["nextRequestId"]}
    draft = api.call(SCALES, body)
    check(draft["questionnaire"]["code"] == code and draft["status"] == "in_progress"
          and draft["result"] is None and api.call(SCALES, body)["id"] == draft["id"],
          f"{code}, начало не идемпотентно")
    return draft


def complete(api, draft, answers, score):
    code = draft["questionnaire"]["code"]
    command = {"action": "complete", "id": draft["id"], "revision": draft["revision"], "answers": answers}
    if code == "PHQ9":
        command["auxiliary_answers"] = {"difficulty": 0}
    saved = api.call(SCALES, command)
    check(saved["status"] == "completed" and saved["id"] == draft["id"] and saved["completedAt"]
          and saved["result"]["total_score"] == score and saved["result"]["not_a_diagnosis"] is True,
          f"{code}, неверные балл или дата")
    completed = datetime.fromisoformat(saved["completedAt"].replace("Z", "+00:00"))  # noqa: FURB162 - Python 3.10
    check(completed.tzinfo is not None, f"{code}, время результата без часового пояса")
    replay = api.call(SCALES, command)
    check(replay["revision"] == saved["revision"] and replay["result"] == saved["result"],
          f"{code}, повтор завершения изменил результат")
    archive = api.call(SCALES, {"action": "list", "code": code})
    check(any(row["id"] == draft["id"] and row["completedAt"] == saved["completedAt"]
              for row in archive["attempts"]), f"{code}, нет результата в истории")


def exercise(api, args):
    health = api.call("/health")
    check(health.get("stage") == "G1" and health.get("clinical") is False, "Это не закрытый G1")
    api.call(REASONING, status=401)
    api.call(COLLEAGUE, status=401)
    api.switch("anya")
    if api.session["owner"]:
        check(api.session["operator"] is True, "У владельца нет полных прав")
        status = api.call(COLLEAGUE)
        check(set(status) == {"login", "active"} and status["login"] == "leo"
              and isinstance(status["active"], bool), "Неверный статус доступа коллеги")
        invitation = api.call("/api/invite", {})
        other = 1 if api.scenario != 1 else 2
        data = {"login": "g1", "password": invitation["code"], "profile": "anya", "scenario": api.scenario}
        api.call("/api/session", {**data, "scenario": other}, 401, session={})
        guest = api.call("/api/session", data, session={})
        check(guest["userId"] == api.session["userId"] and not guest["operator"] and not guest["owner"],
              "Ошибка изоляции приглашения")
        api.call("/api/session", data, 401, session={})
        api.call("/api/switch", {"profile": "katya", "scenario": other}, 403, session=guest)
        api.call(COLLEAGUE, status=404, session=guest)
        for path in (COLLEAGUE, "/api/invite", "/api/explain", "/api/ring/import", "/api/internal/emo/jwks"):
            api.call(path, {}, 404, session=guest)
        api.call("/api/logout", {}, session=guest)
        api.call(CONSENT, status=401, session=guest)
        print("PASS  Одноразовый вход только в одну пару, ограничение прав гостя")
    else:
        api.call(COLLEAGUE, status=404)
        api.call(COLLEAGUE, {}, 404)
        api.call("/api/invite", {}, 404)
        if os.environ.get("APP_LOGIN") == "leo":
            check(api.session["operator"] is True, "Нет доступа коллеги ко всем сценариям")
            print("PASS  Доступ коллеги без управления входом других участников")
    api.call(CONSENT, status=409, owner=str(uuid4()))
    api.call(CONSENT, {"scope": "emo", "granted": True, "expectedRevision": None}, 403)
    api.call(REASONING, status=403)
    api.change(True)
    token, generation = activate(api)
    print("PASS  Аня, подтверждение даты, срок, датировка, таймлайн, clinical=false")
    if args.deepseek:
        result = api.call("/api/explain", {"generation": generation, "confirm": True})
        check(result["clinical"] is False and result["verified"] is True
              and isinstance(result["text"], str) and result["text"].strip(), "Нет проверенного объяснения")
        print("PASS  /api/explain, HTTP 200 и проверенный текст")

    api.switch("katya")
    listing = {"action": "list", "code": "PHQ9"}
    api.call(SCALES, listing, 403)
    api.change(True)
    check(not api.call(SCALES, {"action": "list", "code": "EPDS"})["forms"],
          "EPDS доступна на этапе планирования")
    complete(api, start(api, "GAD7"), {str(i): 0 for i in range(1, 8)}, 0)
    draft = start(api, "PHQ9")
    answers = {"1": 1, "2": 0}
    save = {"action": "save", "id": draft["id"], "revision": draft["revision"], "answers": answers}
    saved = api.call(SCALES, save)
    check(saved["answers"] == answers and not saved["safetyGuidance"], "Не сохранены первые два ответа")
    api.call(SCALES, save, 409)

    api.switch("anya")
    check(api.call(REASONING)["generation"] == generation, "Неверное поколение после возврата")
    api.change(False)
    api.call(REASONING, status=403)
    api.change(True)
    _, fresh = activate(api, token)
    check(generation != fresh, "Старый эпизод восстановлен после отзыва")
    if not args.no_outcome:
        outcome = {"action": "report_outcome", "generation": fresh, "confirm": True}
        api.call(REASONING, {**outcome, "generation": generation}, 409)
        result = api.call(REASONING, outcome, 202)
        check(result["clinical"] is False and result["calendar"]["status"] == "suppressed",
              "Не подтверждено скрытие после исхода")
        final = api.call(REASONING)
        hidden(final)
        check(not final.get("activation"), "После исхода предложено восстановить ту же беременность")
        api.call(REASONING, outcome, 409)
        print("PASS  Исход убрал срок и повторную активацию")
    api.change(False)
    api.call(REASONING, status=403)
    print("PASS  Смена профиля, отзыв, отказ чужим и устаревшим запросам")

    api.switch("katya")
    read = {"action": "read", "id": draft["id"]}
    continued = start(api, "PHQ9")
    restored = api.call(SCALES, read)
    check(continued["id"] == draft["id"] and continued["revision"] == restored["revision"] == saved["revision"]
          and continued["answers"] == restored["answers"] == answers
          and next(i["id"] for i in restored["questionnaire"]["definition"]["items"]
                   if i["id"] not in restored["answers"]) == "3", "Черновик не вернулся к вопросу 3")
    alert = api.call(SCALES, {**save, "revision": restored["revision"], "answers": {"9": 1}})
    check(alert["safetyGuidance"] and alert["status"] == "in_progress" and alert["result"] is None
          and alert["completedAt"] is None and api.call(SCALES, read)["safetyGuidance"],
          "Нет раннего сигнала PHQ-9 до завершения")
    complete(api, alert, {**{str(i): 0 for i in range(1, 10)}, **answers, "9": 1}, 2)
    api.change(False)
    api.call(SCALES, read, 403)
    api.call(SCALES, listing, 403)
    print("PASS  Катя, GAD-7, ограничение EPDS, черновик и ранний сигнал PHQ-9, история и отзыв")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="HTTPS-адрес G1, включая /g1/ при размещении за nginx")
    parser.add_argument("--scenario", type=int, default=32, choices=range(1, 33))
    parser.add_argument("--deepseek", action="store_true")
    parser.add_argument("--no-outcome", action="store_true")
    args = parser.parse_args()
    try:
        api = Gateway(args.base, args.scenario)
        try:
            exercise(api, args)
        finally:
            api.cleanup()
    except Exception as error:  # noqa: BLE001 - не выводить несогласованные данные
        # Внешние исключения могут содержать адрес, заголовки или часть тела запроса.
        print("FAIL ", str(error) if isinstance(error, CheckFailed) else type(error).__name__, file=sys.stderr)
        return 1
    print(f"PASS  G1, сценарий {args.scenario}, выход из сессии")
    return 0


if __name__ == "__main__":
    sys.exit(main())
