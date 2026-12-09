"""Tamper-evident audit trail."""
import json
import sqlite3
import threading

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app import audit, auth, config
from app.main import app

PASSWORD = "correct horse battery"


@pytest.fixture(autouse=True)
def isolated_audit(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "AUDIT_DB_PATH", str(tmp_path / "audit.db"))
    monkeypatch.setattr(config, "AUTH_SECRET_KEY", "s" * 48)
    monkeypatch.setattr(config, "AUTH_DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    return tmp_path / "audit.db"


def _db(path):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def _fill(n=5):
    for i in range(n):
        audit.record("upload", user_id=f"user{i}", ip="203.0.113.5", document_id=f"doc{i}")


# ── the chain ────────────────────────────────────────────────────────────────

def test_an_empty_and_an_untouched_trail_verify():
    assert audit.verify() == (True, 0, None)
    _fill(5)
    ok, checked, problem = audit.verify()
    assert (ok, checked, problem) == (True, 5, None)


def test_entries_are_chained_and_ids_are_sequential(isolated_audit):
    _fill(3)
    rows = _db(isolated_audit).execute("SELECT id, prev_mac, mac FROM audit_log ORDER BY id").fetchall()
    assert [r["id"] for r in rows] == [1, 2, 3]
    assert rows[0]["prev_mac"] == audit.GENESIS
    assert rows[1]["prev_mac"] == rows[0]["mac"] and rows[2]["prev_mac"] == rows[1]["mac"]


@pytest.mark.parametrize("sql,fragment", [
    ("UPDATE audit_log SET event='nothing_happened' WHERE id=3", "entry 3 was altered"),
    ("UPDATE audit_log SET user_id='someone-else' WHERE id=2", "entry 2 was altered"),
    ("UPDATE audit_log SET ts_ms=ts_ms+1000 WHERE id=4", "entry 4 was altered"),
    ("UPDATE audit_log SET details='{}' WHERE id=1", "entry 1 was altered"),
    ("DELETE FROM audit_log WHERE id=3", "entry 3 is missing"),
    ("DELETE FROM audit_log WHERE id=1", "entry 1 is missing"),
])
def test_editing_or_deleting_entries_is_detected(isolated_audit, sql, fragment):
    _fill(5)
    conn = _db(isolated_audit)
    conn.execute(sql)
    conn.commit()
    ok, checked, problem = audit.verify()
    assert ok is False and fragment in problem


def test_a_forged_entry_cannot_be_inserted_without_the_key(isolated_audit):
    _fill(3)
    conn = _db(isolated_audit)
    last = conn.execute("SELECT mac FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()["mac"]
    conn.execute(
        "INSERT INTO audit_log (ts_ms, event, user_id, ip, details, prev_mac, mac) VALUES (1,'login','admin','-','{}',?,?)",
        (last, "f" * 64),
    )
    conn.commit()
    ok, _, problem = audit.verify()
    assert ok is False and "entry 4 was altered or was not written by this application" in problem


def test_removing_the_newest_entries_is_caught_when_the_head_was_kept_elsewhere(isolated_audit):
    _fill(5)
    count, kept_head = audit.head()
    assert count == 5
    conn = _db(isolated_audit)
    conn.execute("DELETE FROM audit_log WHERE id IN (4, 5)")
    conn.commit()
    assert audit.verify()[0] is True  # the chain alone cannot see this...
    ok, _, problem = audit.verify(expect_head=kept_head)  # ...the remembered head can
    assert ok is False and "removed" in problem


def test_a_different_key_cannot_validate_the_trail(monkeypatch):
    _fill(3)
    monkeypatch.setattr(config, "AUTH_SECRET_KEY", "z" * 48)
    assert audit.verify()[0] is False


def test_concurrent_writers_keep_one_valid_chain():
    threads = [threading.Thread(target=lambda n=n: [audit.record("ask", user_id=f"u{n}") for _ in range(10)]) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert audit.verify() == (True, 80, None)


def test_details_are_sanitised_and_bounded(isolated_audit):
    audit.record("upload", user_id="u", note="a" * 500, multi="line1\nline2\r\nline3", **{"Bad Key!": "dropped", "ok_key": 7})
    entry = next(audit.export())
    assert set(entry["details"]) == {"note", "multi", "ok_key"}
    assert len(entry["details"]["note"]) == 200 and "\n" not in entry["details"]["multi"] and entry["details"]["ok_key"] == "7"
    assert audit.verify()[0] is True


def test_export_lists_entries_and_can_filter_by_time(capsys):
    _fill(3)
    entries = list(audit.export())
    assert [e["id"] for e in entries] == [1, 2, 3] and entries[0]["event"] == "upload" and "mac" in entries[0]
    assert list(audit.export(since=4_000_000_000)) == []


def test_command_line_verify_head_and_export(capsys):
    _fill(2)
    assert audit._cli(["verify"]) == 0 and "OK: 2 entries" in capsys.readouterr().out
    assert audit._cli(["head"]) == 0
    count, mac = capsys.readouterr().out.split()
    assert count == "2" and audit._cli(["verify", "--expect-head", mac]) == 0
    assert audit._cli(["verify", "--expect-head", "0" * 64]) == 1
    capsys.readouterr()
    assert audit._cli(["export", "--since", "2000-01-01"]) == 0
    assert len(capsys.readouterr().out.strip().splitlines()) == 2
    assert audit._cli([]) == 2 and audit._cli(["verify", "bogus"]) == 2


# ── what the application records ─────────────────────────────────────────────

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(config, "AUTH_ENABLED", True)
    return TestClient(app)


def test_sign_ins_and_failures_are_recorded_without_secrets(client):
    auth.create_user("alice", PASSWORD)
    client.post("/auth/login", json={"username": "alice", "password": "wrong password!!"})
    client.post("/auth/login", json={"username": "alice", "password": PASSWORD})
    events = [e["event"] for e in audit.export()]
    assert "login_failed" in events and "login" in events
    dump = json.dumps(list(audit.export()))
    assert "wrong password" not in dump and PASSWORD not in dump
    assert audit.verify()[0] is True


def test_questions_uploads_and_deletions_are_recorded_by_id_never_by_content(client, monkeypatch):
    auth.create_user("alice", PASSWORD)
    token = client.post("/auth/login", json={"username": "alice", "password": PASSWORD}).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    secret_question = "Does Jane Doe in room 12 have anaemia?"
    monkeypatch.setattr(main_module, "list_document_records", lambda owner: [
        {"document_id": "d1", "document_name": "r.pdf", "patient_label": "Patient A"}])
    monkeypatch.setattr(main_module, "answer_question", lambda *a, **k: {"answer": "ok", "sources": []})
    monkeypatch.setattr(main_module, "delete_upload", lambda *a, **k: {"document_id": "d1", "document_names": [], "files_removed": 1})
    client.post("/ask", headers=headers, json={"question": secret_question, "document_ids": ["d1"], "patient_label": "Patient A"})
    client.delete("/documents/d1", headers=headers)
    by_event = {e["event"]: e for e in audit.export()}
    assert {"ask", "delete"} <= set(by_event)
    assert by_event["delete"]["details"]["document_id"] == "d1"
    assert by_event["ask"]["user_id"] == auth.authenticate("alice", PASSWORD).id
    dump = json.dumps(list(audit.export()))
    assert "Jane Doe" not in dump and "anaemia" not in dump and token not in dump


def test_a_deletion_is_recorded_before_it_happens(client, monkeypatch):
    auth.create_user("alice", PASSWORD)
    token = client.post("/auth/login", json={"username": "alice", "password": PASSWORD}).json()["access_token"]
    order = []
    monkeypatch.setattr(audit, "record", lambda event, **k: order.append(("audit", event)))
    monkeypatch.setattr(main_module, "delete_upload", lambda *a, **k: order.append(("delete", None)) or {"document_id": "d", "document_names": [], "files_removed": 0})
    client.delete("/documents/d1", headers={"Authorization": f"Bearer {token}"})
    assert order.index(("audit", "delete")) < order.index(("delete", None))


def test_admin_commands_are_recorded(monkeypatch, capsys):
    monkeypatch.setattr(auth.getpass, "getpass", lambda prompt="": PASSWORD)
    assert auth._cli(["create-user", "carol"]) == 0
    assert auth._cli(["disable-user", "carol"]) == 0
    events = {e["event"]: e for e in audit.export()}
    assert {"admin_create_user", "admin_disable_user"} <= set(events) and events["admin_create_user"]["user_id"] == "cli"


# ── failure behaviour ────────────────────────────────────────────────────────

def _break_audit(monkeypatch, tmp_path):
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("x")
    monkeypatch.setattr(config, "AUDIT_DB_PATH", str(blocker / "audit.db"))


def test_strict_mode_fails_closed_when_the_audit_trail_cannot_be_written(client, monkeypatch, tmp_path):
    auth.create_user("alice", PASSWORD)
    _break_audit(monkeypatch, tmp_path)
    monkeypatch.setattr(config, "STRICT", True)
    response = client.post("/auth/login", json={"username": "alice", "password": PASSWORD})
    assert response.status_code == 503 and "audit" in response.json()["detail"].lower()
    assert "access_token" not in response.text


def test_standard_mode_keeps_working_and_logs_the_problem(client, monkeypatch, tmp_path, caplog):
    auth.create_user("alice", PASSWORD)
    _break_audit(monkeypatch, tmp_path)
    response = client.post("/auth/login", json={"username": "alice", "password": PASSWORD})
    assert response.status_code == 200
    assert "Audit trail could not be written" in caplog.text


def test_an_unwritable_trail_raises_a_clear_error(monkeypatch, tmp_path):
    _break_audit(monkeypatch, tmp_path)
    with pytest.raises(audit.AuditError, match="unavailable"):
        audit.record("login", user_id="u")
