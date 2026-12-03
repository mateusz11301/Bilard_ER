from pathlib import Path

from bilard_er.db.repository import Repository
from bilard_er.db.schema import get_connection, init_db
from bilard_er.er.clustering import PositiveEdge, constrained_graph_clustering
from bilard_er.er.engine import EntityResolutionEngine
from bilard_er.normalization.geo import POLISH_CITIES


def _setup_db(tmp_path: Path):
    db_path = tmp_path / "test_bilard.db"
    init_db(db_path)
    conn = get_connection(db_path)
    return conn, Repository(conn)


def test_end_to_end_cyrillic_duplicates_homonyms_and_live(tmp_path: Path):
    conn, repo = _setup_db(tmp_path)
    try:
        wro_lat, wro_lng = POLISH_CITIES["wroclaw"]
        waw_lat, waw_lng = POLISH_CITIES["warszawa"]
        gda_lat, gda_lng = POLISH_CITIES["gdansk"]
        krk_lat, krk_lng = POLISH_CITIES["krakow"]

        # --- Case 1: Cyrillic transliteration (Dzymitry Hryb PZBil <-> Dzmitry Hryb CueScore) ---
        u_hryb_pz = repo.upsert_account(
            source="pzbil", source_id="1738", full_name="Dzymitry Hryb",
            badge="pzbil_official", primary_club="Spider Wrocław",
            primary_city="wroclaw", primary_lat=wro_lat, primary_lng=wro_lng, birth_year=1991, license_no="1738/2019",
        )
        u_hryb_cs = repo.upsert_account(
            source="cuescore", source_id="33857092", full_name="Dzmitry Hryb",
            badge="claimed", country_code="POL", primary_city="wroclaw", primary_lat=wro_lat, primary_lng=wro_lng,
        )

        # --- Case 2: Accidental duplicate (claimed + unverified with shared opponents in Warszawa) ---
        u_dup_claimed = repo.upsert_account(
            source="cuescore", source_id="93513802", full_name="Paweł Kowalski",
            badge="claimed", country_code="POL", primary_city="warszawa", primary_lat=waw_lat, primary_lng=waw_lng,
        )
        u_dup_unver = repo.upsert_account(
            source="cuescore", source_id="87748102", full_name="Pawel Kowalski",
            badge="unverified", country_code="", primary_city="warszawa", primary_lat=waw_lat, primary_lng=waw_lng,
        )
        # Opponents for social graph
        opps = [
            repo.upsert_account(source="cuescore", source_id=str(500 + i), full_name=f"Rywal {i} Testowy", badge="claimed")
            for i in range(4)
        ]
        t1 = repo.upsert_tournament(source="cuescore", source_id="t1", name="147 Break Cup 1", norm_name="147 break cup 1", start_date="2026-05-01", city="warszawa", norm_city="warszawa", lat=waw_lat, lng=waw_lng)
        t2 = repo.upsert_tournament(source="cuescore", source_id="t2", name="147 Break Cup 2", norm_name="147 break cup 2", start_date="2026-05-15", city="warszawa", norm_city="warszawa", lat=waw_lat, lng=waw_lng)
        repo.upsert_participation(account_uid=u_dup_claimed, tournament_uid=t1, source="cuescore", event_date="2026-05-01", norm_city="warszawa", lat=waw_lat, lng=waw_lng)
        repo.upsert_participation(account_uid=u_dup_unver, tournament_uid=t2, source="cuescore", event_date="2026-05-15", norm_city="warszawa", lat=waw_lat, lng=waw_lng)
        for i, o in enumerate(opps):
            repo.upsert_match(match_uid=f"m1_{i}", source="cuescore", tournament_uid=t1, match_date="2026-05-01", account_a_uid=u_dup_claimed, account_b_uid=o, score_a=5, score_b=2, winner_uid=u_dup_claimed)
            repo.upsert_match(match_uid=f"m2_{i}", source="cuescore", tournament_uid=t2, match_date="2026-05-15", account_a_uid=u_dup_unver, account_b_uid=o, score_a=5, score_b=3, winner_uid=u_dup_unver)

        # --- Case 3A: Homonyms playing in the EXACT SAME tournament -> CANNOT_LINK ---
        u_hom1 = repo.upsert_account(source="cuescore", source_id="7001", full_name="Grzegorz Kowalski", badge="claimed", primary_city="warszawa", primary_lat=waw_lat, primary_lng=waw_lng)
        u_hom2 = repo.upsert_account(source="cuescore", source_id="7002", full_name="Grzegorz Kowalski", badge="unverified", primary_city="warszawa", primary_lat=waw_lat, primary_lng=waw_lng)
        repo.upsert_participation(account_uid=u_hom1, tournament_uid=t1, source="cuescore", event_date="2026-05-01", norm_city="warszawa", lat=waw_lat, lng=waw_lng)
        repo.upsert_participation(account_uid=u_hom2, tournament_uid=t1, source="cuescore", event_date="2026-05-01", norm_city="warszawa", lat=waw_lat, lng=waw_lng)

        # --- Case 3B: Spatio-temporal CANNOT_LINK (same exact day in Gdańsk vs Kraków) ---
        u_st1 = repo.upsert_account(source="cuescore", source_id="8001", full_name="Tomasz Nowak", badge="claimed", primary_city="gdansk", primary_lat=gda_lat, primary_lng=gda_lng)
        u_st2 = repo.upsert_account(source="cuescore", source_id="8002", full_name="Tomasz Nowak", badge="claimed", primary_city="krakow", primary_lat=krk_lat, primary_lng=krk_lng)
        t_gda = repo.upsert_tournament(source="cuescore", source_id="tgda", name="Gdansk Open", norm_name="gdansk open", start_date="2026-06-10", city="gdansk", norm_city="gdansk", lat=gda_lat, lng=gda_lng)
        t_krk = repo.upsert_tournament(source="cuescore", source_id="tkrk", name="Krakow Open", norm_name="krakow open", start_date="2026-06-10", city="krakow", norm_city="krakow", lat=krk_lat, lng=krk_lng)
        repo.upsert_participation(account_uid=u_st1, tournament_uid=t_gda, source="cuescore", event_date="2026-06-10", norm_city="gdansk", lat=gda_lat, lng=gda_lng)
        repo.upsert_participation(account_uid=u_st2, tournament_uid=t_krk, source="cuescore", event_date="2026-06-10", norm_city="krakow", lat=krk_lat, lng=krk_lng)

        conn.commit()

        engine = EntityResolutionEngine(conn, model_dir=tmp_path / "models")
        engine.resolve_all_batch(rebuild_features=True)

        def gid_of(uid: str) -> str:
            return conn.execute("SELECT golden_id FROM identity_links WHERE account_uid=?", (uid,)).fetchone()["golden_id"]

        # Assert Case 1: Cyrillic Dzymitry Hryb == Dzmitry Hryb
        assert gid_of(u_hryb_pz) == gid_of(u_hryb_cs), "Cyrillic transliteration pair should merge!"

        # Assert Case 2: Claimed + Unverified duplicate with same city & opponents merged
        assert gid_of(u_dup_claimed) == gid_of(u_dup_unver), "Duplicate claimed+unverified account should merge!"

        # Assert Case 3A: Same-tournament homonyms NEVER merged
        assert gid_of(u_hom1) != gid_of(u_hom2), "Same-tournament homonyms MUST NOT merge!"

        # Assert Case 3B: Spatio-temporal distant same-day homonyms NEVER merged
        assert gid_of(u_st1) != gid_of(u_st2), "Same-day distant-city homonyms MUST NOT merge!"

        # --- Case 4: Real-time live streaming resolution of a newly arriving typo account ---
        u_hryb_typo = repo.upsert_account(
            source="cuescore", source_id="999999", full_name="Dmitry Hryb",
            badge="unverified", primary_city="wroclaw", primary_lat=wro_lat, primary_lng=wro_lng,
        )
        conn.commit()
        live_res = engine.resolve_account_live(u_hryb_typo)
        assert live_res["action"] == "merged", f"Expected live merge, got {live_res}"
        assert gid_of(u_hryb_typo) == gid_of(u_hryb_pz), "Live record should attach to existing Hryb Golden Player!"
    finally:
        conn.close()


def test_constrained_clustering_blocks_transitive_bridge():
    # A ~ B (0.99), B ~ C (0.97), but CANNOT_LINK(A, C) -> A and C must NEVER end up in the same cluster!
    res = constrained_graph_clustering(
        nodes=["A", "B", "C"],
        positive_edges=[
            PositiveEdge("A", "B", 0.99, "auto_ml"),
            PositiveEdge("B", "C", 0.97, "auto_ml"),
        ],
        cannot_link_pairs={("A", "C"): "same_tournament"},
    )
    assert len(res.clusters) == 2
    assert len(res.blocked_merges) == 1
    assert {"A", "B"} in res.clusters
    assert {"C"} in res.clusters


def test_precision_guardrails_distinct_surnames_siblings_travel_and_placeholders(tmp_path: Path):
    from bilard_er.connectors.cuescore import CueScoreConnector

    conn, repo = _setup_db(tmp_path)
    try:
        waw_lat, waw_lng = POLISH_CITIES["warszawa"]
        bia_lat, bia_lng = POLISH_CITIES["bialystok"]
        lod_lat, lod_lng = POLISH_CITIES["lodz"]

        # 1. Placeholder & team/doubles accounts must be rejected at ingestion
        cs = CueScoreConnector(repo)
        assert cs._ingest_player_object({"playerId": 9001, "name": "Wolny Los1"}) is None
        assert cs._ingest_player_object({"playerId": 9002, "name": "Wolny Los 11"}) is None
        assert cs._ingest_player_object({"playerId": 9003, "name": "W.O."}) is None
        assert cs._ingest_player_object({"playerId": 15478708, "name": "Paweł Ostrowski/ Piotr Wójcik"}) is None
        assert cs._ingest_player_object({"playerId": 9005, "name": "Team A", "teamId": 55}) is None
        assert cs._ingest_player_object({"playerId": 9004, "name": "Janusz Testowy"}) is not None

        # Pre-existing legacy team/doubles rows in DB must be purged cleanly during batch resolve
        u_legacy_pair = repo.upsert_account(source="cuescore", source_id="15478708", full_name="Paweł Ostrowski/ Piotr Wójcik", badge="unverified")
        u_legacy_team = repo.upsert_account(source="pzbil", source_id="7413", full_name="- UKS 13 Joker -", badge="pzbil_official")

        # 2. Distinct surnames in same city with shared opponents MUST NOT auto-merge
        u_kow = repo.upsert_account(source="cuescore", source_id="101", full_name="Marcin Kowalewski", badge="claimed", primary_city="warszawa", primary_lat=waw_lat, primary_lng=waw_lng)
        u_wal = repo.upsert_account(source="cuescore", source_id="102", full_name="Marcin Waliszewski", badge="unverified", primary_city="warszawa", primary_lat=waw_lat, primary_lng=waw_lng)
        u_paw = repo.upsert_account(source="cuescore", source_id="103", full_name="Artur Pawłowski", badge="claimed", primary_city="warszawa", primary_lat=waw_lat, primary_lng=waw_lng)
        u_pal = repo.upsert_account(source="cuescore", source_id="104", full_name="Artur Pałkowski", badge="unverified", primary_city="warszawa", primary_lat=waw_lat, primary_lng=waw_lng)

        opps = [repo.upsert_account(source="cuescore", source_id=str(800 + i), full_name=f"Przeciwnik {i} Klubowy", badge="claimed") for i in range(4)]
        t_a = repo.upsert_tournament(source="cuescore", source_id="ta", name="Warsaw Cup A", norm_name="warsaw cup a", start_date="2026-09-01", city="warszawa", norm_city="warszawa", lat=waw_lat, lng=waw_lng)
        t_b = repo.upsert_tournament(source="cuescore", source_id="tb", name="Warsaw Cup B", norm_name="warsaw cup b", start_date="2026-09-10", city="warszawa", norm_city="warszawa", lat=waw_lat, lng=waw_lng)
        for i, o in enumerate(opps):
            repo.upsert_match(match_uid=f"mk_{i}", source="cuescore", tournament_uid=t_a, match_date="2026-09-01", account_a_uid=u_kow, account_b_uid=o, score_a=4, score_b=2, winner_uid=u_kow)
            repo.upsert_match(match_uid=f"mw_{i}", source="cuescore", tournament_uid=t_b, match_date="2026-09-10", account_a_uid=u_wal, account_b_uid=o, score_a=4, score_b=1, winner_uid=u_wal)
            repo.upsert_match(match_uid=f"mp1_{i}", source="cuescore", tournament_uid=t_a, match_date="2026-09-01", account_a_uid=u_paw, account_b_uid=o, score_a=4, score_b=3, winner_uid=u_paw)
            repo.upsert_match(match_uid=f"mp2_{i}", source="cuescore", tournament_uid=t_b, match_date="2026-09-10", account_a_uid=u_pal, account_b_uid=o, score_a=4, score_b=3, winner_uid=u_pal)

        # 3. Siblings in the same club (Maciej Czarnecki vs Marceli Czarnecki) MUST NOT auto-merge
        u_sib1 = repo.upsert_account(source="pzbil", source_id="201", full_name="Maciej Czarnecki", badge="pzbil_official", primary_club="Frame Łódź", primary_city="lodz", primary_lat=lod_lat, primary_lng=lod_lng)
        u_sib2 = repo.upsert_account(source="cuescore", source_id="202", full_name="Marceli Czarnecki", badge="claimed", primary_club="Frame Łódź", primary_city="lodz", primary_lat=lod_lat, primary_lng=lod_lng)

        # 4. National championship travel (Białystok home club <-> Łódź MPA linked tournament) MUST auto-merge
        u_nat_pz = repo.upsert_account(source="pzbil", source_id="301", full_name="Stanisław Antonowicz", badge="pzbil_official", primary_club="Zakątek Białystok", primary_city="bialystok", primary_lat=bia_lat, primary_lng=bia_lng)
        u_nat_cs = repo.upsert_account(source="cuescore", source_id="302", full_name="Stanisław Antonowicz", badge="claimed", primary_city="lodz", primary_lat=lod_lat, primary_lng=lod_lng)
        t_mpa_pz = repo.upsert_tournament(source="pzbil", source_id="mpa_pz", name="Mistrzostwa Polski Amatorów 2026", norm_name="mistrzostwa polski amatorow 2026", start_date="2026-10-15", city="lodz", norm_city="lodz", lat=lod_lat, lng=lod_lng)
        t_mpa_cs = repo.upsert_tournament(source="cuescore", source_id="mpa_cs", name="MIRAI MPA 2026", norm_name="mirai mpa 2026", start_date="2026-10-15", city="lodz", norm_city="lodz", lat=lod_lat, lng=lod_lng)
        repo.upsert_participation(account_uid=u_nat_pz, tournament_uid=t_mpa_pz, source="pzbil", event_date="2026-10-15", norm_city="bialystok", lat=bia_lat, lng=bia_lng)
        repo.upsert_participation(account_uid=u_nat_cs, tournament_uid=t_mpa_cs, source="cuescore", event_date="2026-10-15", norm_city="lodz", lat=lod_lat, lng=lod_lng)
        conn.execute(
            "INSERT INTO tournament_links (pzbil_tournament_uid, cuescore_tournament_uid, similarity, date_diff_days, created_at) VALUES (?, ?, 0.99, 0, '2026-10-15T00:00:00Z')",
            (t_mpa_pz, t_mpa_cs),
        )
        conn.commit()

        engine = EntityResolutionEngine(conn, model_dir=tmp_path / "models")
        engine.resolve_all_batch(rebuild_features=True)

        def gid_of(uid: str) -> str:
            return conn.execute("SELECT golden_id FROM identity_links WHERE account_uid=?", (uid,)).fetchone()["golden_id"]

        assert gid_of(u_kow) != gid_of(u_wal), "Marcin Kowalewski and Marcin Waliszewski MUST NOT merge!"
        assert gid_of(u_paw) != gid_of(u_pal), "Artur Pawłowski and Artur Pałkowski MUST NOT merge!"
        assert gid_of(u_sib1) != gid_of(u_sib2), "Siblings Maciej and Marceli Czarnecki MUST NOT merge!"
        assert gid_of(u_nat_pz) == gid_of(u_nat_cs), "National championship travel match with tournament bridge MUST auto-merge!"
        assert conn.execute("SELECT 1 FROM source_accounts WHERE account_uid IN (?, ?)", (u_legacy_pair, u_legacy_team)).fetchone() is None
    finally:
        conn.close()


def test_transitive_equivalence_and_negation_closure(tmp_path: Path):
    import pytest
    from bilard_er.db.repository import ordered_pair

    conn, repo = _setup_db(tmp_path)
    try:
        # 6 accounts with identical name (homonym cluster A = {1,2,5} vs homonym cluster B = {3,4,6})
        uids = [
            repo.upsert_account(
                source="cuescore",
                source_id=f"hom_{i}",
                full_name="Michał Zieliński",
                badge="unverified",
            )
            for i in range(1, 7)
        ]
        u1, u2, u3, u4, u5, u6 = uids
        conn.commit()

        engine = EntityResolutionEngine(conn, model_dir=tmp_path / "models")
        engine.resolve_all_batch(rebuild_features=True)

        def rev_row(a: str, b: str):
            x, y = ordered_pair(a, b)
            return conn.execute(
                "SELECT id, status FROM review_queue WHERE account_uid_a=? AND account_uid_b=?",
                (x, y),
            ).fetchone()

        def pending_count() -> int:
            return int(conn.execute("SELECT COUNT(*) FROM review_queue WHERE status='pending'").fetchone()[0])

        def gid_of(u: str) -> str:
            return conn.execute("SELECT golden_id FROM identity_links WHERE account_uid=?", (u,)).fetchone()["golden_id"]

        # Initially all 15 pairs of 6 identical unverified accounts should be pending
        assert pending_count() == 15

        # Step 1: 1 == 2 -> immediately collapses 4 duplicate cluster pairs: (2,3), (2,4), (2,5), (2,6)
        res1 = engine.apply_human_decision(rev_row(u1, u2)["id"], "approved_merge")
        assert res1["status"] == "merged"
        assert res1["auto_closed_duplicates"] == 4
        assert gid_of(u1) == gid_of(u2)
        assert pending_count() == 10
        for other in (u3, u4, u5, u6):
            assert rev_row(u2, other)["status"] == "auto_resolved_duplicate"

        # Step 2: {1,2} != {3} via rejecting the single remaining representative (1, 3)
        res2 = engine.apply_human_decision(rev_row(u1, u3)["id"], "rejected_split")
        assert res2["status"] == "rejected_and_blocked"
        assert pending_count() == 9

        # Step 3: 3 == 4 ->
        #   - (1, 4) crosses {1,2} != {3,4} => auto_resolved_conflict
        #   - (4, 5) and (4, 6) duplicate (3, 5) and (3, 6) => auto_resolved_duplicate
        res3 = engine.apply_human_decision(rev_row(u3, u4)["id"], "approved_merge")
        assert res3["auto_closed_conflicts"] == 1
        assert res3["auto_closed_duplicates"] == 2
        assert rev_row(u1, u4)["status"] == "auto_resolved_conflict"
        assert rev_row(u4, u5)["status"] == "auto_resolved_duplicate"
        assert rev_row(u4, u6)["status"] == "auto_resolved_duplicate"
        assert pending_count() == 5  # (1,5), (1,6), (3,5), (3,6), (5,6)

        # Step 4: Expand left side with 1 == 5 ->
        #   - (3, 5) now crosses {1,2,5} != {3,4} => auto_resolved_conflict
        #   - (5, 6) duplicates (1, 6) => auto_resolved_duplicate
        res4 = engine.apply_human_decision(rev_row(u1, u5)["id"], "approved_merge")
        assert res4["auto_closed_conflicts"] == 1
        assert res4["auto_closed_duplicates"] == 1
        assert rev_row(u3, u5)["status"] == "auto_resolved_conflict"
        assert rev_row(u5, u6)["status"] == "auto_resolved_duplicate"
        assert pending_count() == 2  # only (1,6) and (3,6) left!

        # Step 5: Expand right side with 3 == 6 ->
        #   - (1, 6) now crosses {1,2,5} != {3,4,6} => auto_resolved_conflict
        res5 = engine.apply_human_decision(rev_row(u3, u6)["id"], "approved_merge")
        assert res5["auto_closed_conflicts"] == 1
        assert rev_row(u1, u6)["status"] == "auto_resolved_conflict"
        assert pending_count() == 0

        # Guardrail: trying to force-merge conflicting clusters via an indirect pair raises RuntimeError
        with pytest.raises(RuntimeError, match="Konflikt przechodni"):
            engine.apply_human_decision(rev_row(u2, u4)["id"], "approved_merge")

        # Batch re-run MUST keep {1,2,5} and {3,4,6} strictly separated and NEVER re-queue any cross pair
        batch_res = engine.resolve_all_batch(rebuild_features=False)
        assert batch_res["review_queue_added"] == 0
        assert gid_of(u1) == gid_of(u2) == gid_of(u5)
        assert gid_of(u3) == gid_of(u4) == gid_of(u6)
        assert gid_of(u1) != gid_of(u3)
        assert pending_count() == 0

        # Manual split of u5 from {1,2,5} must cleanly reopen u5's comparison against {3,4,6} (just 1 deduplicated card!)
        split_res = engine.manual_split_account(u5)
        assert split_res["status"] == "split"
        assert gid_of(u5) != gid_of(u1)
        assert pending_count() == 1  # single representative comparing {u5} vs {3,4,6}

        # Live resolution of a 7th account matching {1,2} via MUST_LINK MUST auto-close pending pairs to {3,4,6}
        u7 = repo.upsert_account(source="cuescore", source_id="hom_7", full_name="Michał Zieliński", badge="unverified")
        repo.add_constraint(u1, u7, "MUST_LINK", "test live link", "human")
        conn.commit()
        live_out = engine.resolve_account_live(u7)
        assert live_out["action"] == "merged"
        assert gid_of(u7) == gid_of(u1)
        for other in (u3, u4, u6):
            row = rev_row(u7, other)
            if row:
                assert row["status"] == "auto_resolved_conflict"
    finally:
        conn.close()



