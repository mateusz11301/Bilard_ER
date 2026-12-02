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
