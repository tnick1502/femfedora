from uuid import uuid4

from conftest import obs
from fastapi.testclient import TestClient
from pregnancy_core.api import create_app


def test_binding_lifecycle(env):
    core, clock, _ = env
    api = TestClient(create_app(core, api_keys={k: [k] for k in ("app", "delete", "events", "preview")}))
    path = "/v1/episodes/" + str(uuid4())
    app, purge = {"X-Api-Key": "app"}, {"X-Api-Key": "delete"}
    body = {"person_id": str(uuid4()), "tz": "Europe/Moscow"}
    pid = api.put(path, headers=app, json=body).json()["id"]
    assert api.put(path, headers=app, json=body).json() == {"id": pid}
    assert api.put(path, headers=app, json={**body, "tz": "UTC"}).status_code == 409
    assert api.put(path, headers=purge, json=body).status_code == 403
    rows = [obs("lab.hb", 111, clock, "value"), obs("lab.hb", 112, clock, "lab", source="lab")]
    assert core.ingest(pid, rows)["accepted"] == 2
    result = api.get(path + "/observations", headers=app).json()
    assert [r["source_ref"] for r in result["observations"]] == ["value"]
    assert set(result["observations"][0]) == {"source_ref", "concept", "status", "observed_at"}
    assert api.delete(path, headers=app).status_code == 403
    assert api.get("/v1/pregnancies/" + pid + "/state", headers=purge).status_code == 403
    for target in (path, "/v1/episodes/" + str(uuid4())):
        for _ in range(2):
            assert api.delete(target, headers=purge).status_code == 204
        assert api.put(target, headers=app, json=body).status_code == 410
    for table in ("pregnancy", "observation", "snapshot", "outbox", "safety_incident"):
        assert not core.db.q(f"SELECT * FROM {table}")
