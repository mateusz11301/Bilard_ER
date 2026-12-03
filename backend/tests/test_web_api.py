import os
from pathlib import Path

from fastapi.testclient import TestClient

from bilard_er.db.repository import Repository
from bilard_er.db.schema import get_connection, init_db
from bilard_er.er.engine import EntityResolutionEngine
from bilard_er.web.app import app


def test_web_api_stats_review_and_golden(tmp_path: Path):
    db_path = tmp_path / "web_test.db"
    os.environ["BILARD_DB_PATH"] = str(db_path)
    init_db(db_path)
    conn = get_connection(db_path)
    repo = Repository(conn)
    repo.upsert_account(source="pzbil", source_id="1", full_name="Paweł Włodarczyk", badge="pzbil_official", primary_city="lodz")
    repo.upsert_account(source="cuescore", source_id="2", full_name="Pawel Wlodarczyk", badge="unverified", primary_city="")
    repo.upsert_account(source="pzbil", source_id="3", full_name="Tomasz Wendicki", badge="pzbil_official", primary_city="gdansk", primary_club="Green Club Gdańsk")
    repo.upsert_account(source="cuescore", source_id="4", full_name='Tomek "Wendka" Wendicki', badge="claimed", primary_city="gdansk", primary_club="Green Club Gdańsk")
    conn.commit()
    EntityResolutionEngine(conn, model_dir=tmp_path / "models").resolve_all_batch(rebuild_features=True)
    conn.close()

    client = TestClient(app)
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "Bilard Entity Resolution" in r_idx.text

    r_stats = client.get("/api/stats")
    assert r_stats.status_code == 200
    assert r_stats.json()["total_accounts"] == 4

    # Search in review queue (diacritic-free search!)
    r_rev = client.get("/api/review-queue?status=pending&q=Wlodarczyk")
    assert r_rev.status_code == 200
    assert r_rev.json()["total"] == 1

    r_rev_empty = client.get("/api/review-queue?status=pending&q=NieistniejacyGraczXYZ")
    assert r_rev_empty.status_code == 200
    assert r_rev_empty.json()["total"] == 0

    # Search in Golden Players by alias/nickname on linked sub-account ("Wendka") and city ("gdansk")
    r_gold_alias = client.get("/api/golden-players?filter_mode=all&q=Wendka")
    assert r_gold_alias.status_code == 200
    assert r_gold_alias.json()["total"] == 1
    assert r_gold_alias.json()["items"][0]["accounts_count"] == 2

    r_gold_city = client.get("/api/golden-players?filter_mode=cross_platform&q=gdansk")
    assert r_gold_city.status_code == 200
    assert r_gold_city.json()["total"] == 1

    r_gold_empty = client.get("/api/golden-players?filter_mode=all&q=NieistniejacyGraczXYZ")
    assert r_gold_empty.status_code == 200
    assert r_gold_empty.json()["total"] == 0


def test_web_api_transitive_closure_and_conflict_guard(tmp_path: Path):
    db_path = tmp_path / "web_trans.db"
    os.environ["BILARD_DB_PATH"] = str(db_path)
    init_db(db_path)
    conn = get_connection(db_path)
    repo = Repository(conn)
    for sid in ("10", "20", "30"):
        repo.upsert_account(source="cuescore", source_id=sid, full_name="Adam Wiśniewski", badge="unverified")
    conn.commit()
    EntityResolutionEngine(conn, model_dir=tmp_path / "models").resolve_all_batch(rebuild_features=True)
    conn.close()

    client = TestClient(app)
    items = client.get("/api/review-queue?status=pending").json()["items"]
    assert len(items) == 3

    def find_id(a: str, b: str) -> int:
        pair = {a, b}
        for it in items:
            if {it["account_a"]["account_uid"], it["account_b"]["account_uid"]} == pair:
                return it["id"]
        raise AssertionError(f"Pair {pair} not found")

    id_12 = find_id("cuescore:10", "cuescore:20")
    id_23 = find_id("cuescore:20", "cuescore:30")
    id_13 = find_id("cuescore:10", "cuescore:30")

    # Step 1: Merge 10 == 20 -> automatically collapses duplicate cluster-pair card (20, 30)!
    r1 = client.post(f"/api/review-queue/{id_12}/decide", json={"decision": "approved_merge"})
    assert r1.status_code == 200
    assert r1.json()["auto_closed_duplicates"] == 1

    # Only 1 pending card remains ((10, 30)), and it includes the 2-account merged cluster context!
    pending_after_1 = client.get("/api/review-queue?status=pending").json()
    assert pending_after_1["total"] == 1
    rem_item = pending_after_1["items"][0]
    assert rem_item["id"] == id_13
    assert rem_item["cluster_a"]["accounts_count"] == 2
    assert client.get("/api/review-queue?status=auto_resolved_duplicate").json()["total"] == 1

    # Step 2: Reject (10, 30) -> pending queue drops to 0!
    r2 = client.post(f"/api/review-queue/{id_13}/decide", json={"decision": "rejected_split"})
    assert r2.status_code == 200
    assert client.get("/api/review-queue?status=pending").json()["total"] == 0

    # Step 3: Trying to force-merge (20, 30) via API must return HTTP 409 Conflict!
    r_conflict = client.post(f"/api/review-queue/{id_23}/decide", json={"decision": "approved_merge"})
    assert r_conflict.status_code == 409


