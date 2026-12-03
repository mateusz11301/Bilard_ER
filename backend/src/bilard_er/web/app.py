from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from bilard_er.config import DEFAULT_DB_PATH
from bilard_er.connectors.cuescore import CueScoreConnector
from bilard_er.connectors.pzbil import PZBilConnector
from bilard_er.db.repository import Repository
from bilard_er.db.schema import get_connection, init_db
from bilard_er.er.engine import EntityResolutionEngine
from bilard_er.er.scorer import train_active_learning_model, train_splink_em_weights
from bilard_er.features.builder import rebuild_account_features
from bilard_er.normalization.names import normalize_text, slavic_canonical

from contextlib import asynccontextmanager

STATIC_DIR = Path(__file__).resolve().parent / "static"

_bg_job_status: dict[str, Any] = {"running": False, "last_job": None, "last_result": None, "error": None}


def _db_path() -> Path:
    return Path(os.environ.get("BILARD_DB_PATH", str(DEFAULT_DB_PATH)))


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    db_path = _db_path()
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        EntityResolutionEngine(conn).prune_review_queue()
        conn.commit()
    finally:
        conn.close()
    yield


app = FastAPI(title="Bilard Entity Resolution – CueScore + PZBil", version="0.2.0", lifespan=_lifespan)


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/stats")
def api_stats() -> dict[str, Any]:
    conn = get_connection(_db_path())
    try:
        st = Repository(conn).get_stats()
        st["job_status"] = _bg_job_status
        return st
    finally:
        conn.close()


def _account_search_clause(alias: str, q_raw: str) -> tuple[str, list[Any]]:
    """Build SQL LIKE clause matching raw text, diacritic-folded name, Slavic canonical surname, club, city, license, or ID."""
    q_clean = q_raw.strip()
    like_raw = f"%{q_clean}%"
    norm_q = normalize_text(q_clean)
    like_norm = f"%{norm_q}%" if norm_q else like_raw
    canon_q = slavic_canonical(q_clean)
    like_canon = f"%{canon_q}%" if canon_q else like_norm

    parts = [
        f"{alias}.full_name LIKE ?",
        f"({alias}.norm_first || ' ' || {alias}.norm_last) LIKE ?",
        f"({alias}.norm_last || ' ' || {alias}.norm_first) LIKE ?",
        f"{alias}.canon_last LIKE ?",
        f"{alias}.primary_club LIKE ?",
        f"{alias}.primary_city LIKE ?",
        f"{alias}.license_no LIKE ?",
        f"{alias}.account_uid LIKE ?",
        f"{alias}.source_id LIKE ?",
    ]
    params: list[Any] = [
        like_raw,
        like_norm,
        like_norm,
        like_canon,
        like_raw,
        like_norm,
        like_raw,
        like_raw,
        like_raw,
    ]
    return "(" + " OR ".join(parts) + ")", params


def _cluster_summary_for_account(conn: Any, account_uid: str) -> dict[str, Any] | None:
    link = conn.execute("SELECT golden_id FROM identity_links WHERE account_uid=?", (account_uid,)).fetchone()
    if not link:
        return None
    gp = conn.execute("SELECT * FROM golden_players WHERE golden_id=?", (link["golden_id"],)).fetchone()
    if not gp:
        return None
    members = conn.execute(
        """
        SELECT sa.account_uid, sa.source, sa.full_name, sa.primary_city, sa.primary_club
        FROM identity_links il
        JOIN source_accounts sa ON il.account_uid = sa.account_uid
        WHERE il.golden_id = ?
        ORDER BY sa.source ASC, sa.tournaments_count DESC
        """,
        (gp["golden_id"],),
    ).fetchall()
    return {
        "golden_id": gp["golden_id"],
        "canonical_name": gp["canonical_name"],
        "birth_year": gp["birth_year"],
        "license_no": gp["license_no"],
        "primary_club": gp["primary_club"],
        "primary_city": gp["primary_city"],
        "tournaments_total": gp["tournaments_total"],
        "accounts_count": gp["accounts_count"],
        "members": [dict(m) for m in members],
    }


@app.get("/api/review-queue")
def api_review_queue(
    status: str = Query("pending"),
    q: str = Query(""),
    limit: int = Query(30, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    conn = get_connection(_db_path())
    try:
        where = ["1=1"]
        params: list[Any] = []
        if status != "all":
            where.append("rq.status = ?")
            params.append(status)

        if q.strip():
            # Multi-token AND search across either account A or account B or explanation text
            for tok in q.strip().split():
                clause_a, pa = _account_search_clause("a", tok)
                clause_b, pb = _account_search_clause("b", tok)
                like_tok = f"%{tok}%"
                where.append(f"({clause_a} OR {clause_b} OR rq.explanation_json LIKE ?)")
                params.extend([*pa, *pb, like_tok])

        where_sql = " AND ".join(where)
        base_from = """
            FROM review_queue rq
            JOIN source_accounts a ON rq.account_uid_a = a.account_uid
            JOIN source_accounts b ON rq.account_uid_b = b.account_uid
        """
        total = int(conn.execute(f"SELECT COUNT(*) {base_from} WHERE {where_sql}", params).fetchone()[0])
        rows = conn.execute(
            f"""
            SELECT rq.*
            {base_from}
            WHERE {where_sql}
            ORDER BY rq.match_prob DESC, rq.id ASC
            LIMIT ? OFFSET ?
            """,
            [*params, limit, offset],
        ).fetchall()

        items = []
        for r in rows:
            acc_a = conn.execute("SELECT * FROM source_accounts WHERE account_uid=?", (r["account_uid_a"],)).fetchone()
            acc_b = conn.execute("SELECT * FROM source_accounts WHERE account_uid=?", (r["account_uid_b"],)).fetchone()
            if not acc_a or not acc_b:
                continue
            items.append(
                {
                    "id": r["id"],
                    "match_prob": r["match_prob"],
                    "bayes_log_odds": r["bayes_log_odds"],
                    "status": r["status"],
                    "features": json.loads(r["features_json"]),
                    "explanation": json.loads(r["explanation_json"]),
                    "account_a": _format_account(dict(acc_a)),
                    "account_b": _format_account(dict(acc_b)),
                    "cluster_a": _cluster_summary_for_account(conn, r["account_uid_a"]),
                    "cluster_b": _cluster_summary_for_account(conn, r["account_uid_b"]),
                }
            )
        return {"total": total, "offset": offset, "limit": limit, "items": items}
    finally:
        conn.close()


class ReviewDecisionReq(BaseModel):
    decision: str  # 'approved_merge' | 'rejected_split' | 'skipped'
    reviewer: str = "web_user"


@app.post("/api/review-queue/{review_id}/decide")
def api_decide_review(review_id: int, req: ReviewDecisionReq) -> dict[str, Any]:
    if req.decision not in ("approved_merge", "rejected_split", "skipped"):
        raise HTTPException(status_code=400, detail="Invalid decision")
    conn = get_connection(_db_path())
    try:
        engine = EntityResolutionEngine(conn)
        return engine.apply_human_decision(review_id, req.decision, req.reviewer)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    finally:
        conn.close()


@app.get("/api/golden-players")
def api_golden_players(
    q: str = Query(""),
    filter_mode: str = Query("all"),  # 'all' | 'cross_platform' | 'multi_account' | 'single_account'
    limit: int = Query(40, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    conn = get_connection(_db_path())
    try:
        where = ["1=1"]
        params: list[Any] = []
        if q.strip():
            # Multi-token AND search across Golden Player fields AND all linked source accounts (aliases, nicknames, IDs, diacritic-free)
            for tok in q.strip().split():
                like_tok = f"%{tok}%"
                norm_tok = normalize_text(tok)
                like_norm = f"%{norm_tok}%" if norm_tok else like_tok
                sub_clause, sub_params = _account_search_clause("sa", tok)
                where.append(
                    f"""(
                        gp.canonical_name LIKE ?
                        OR gp.primary_club LIKE ?
                        OR gp.primary_city LIKE ?
                        OR gp.license_no LIKE ?
                        OR gp.golden_id LIKE ?
                        OR EXISTS (
                            SELECT 1 FROM identity_links il
                            JOIN source_accounts sa ON il.account_uid = sa.account_uid
                            WHERE il.golden_id = gp.golden_id AND {sub_clause}
                        )
                    )"""
                )
                params.extend([like_tok, like_tok, like_norm, like_tok, like_tok, *sub_params])

        if filter_mode == "cross_platform":
            where.append("gp.has_pzbil=1 AND gp.has_cuescore=1")
        elif filter_mode == "multi_account":
            where.append("gp.accounts_count > 1")
        elif filter_mode == "single_account":
            where.append("gp.accounts_count = 1")

        where_sql = " AND ".join(where)
        total = int(conn.execute(f"SELECT COUNT(*) FROM golden_players gp WHERE {where_sql}", params).fetchone()[0])
        rows = conn.execute(
            f"""
            SELECT gp.* FROM golden_players gp
            WHERE {where_sql}
            ORDER BY gp.accounts_count DESC, gp.tournaments_total DESC, gp.canonical_name ASC
            LIMIT ? OFFSET ?
            """,
            [*params, limit, offset],
        ).fetchall()

        results = []
        for r in rows:
            g = dict(r)
            links = conn.execute(
                """
                SELECT il.match_confidence, il.link_method, sa.*
                FROM identity_links il
                JOIN source_accounts sa ON il.account_uid = sa.account_uid
                WHERE il.golden_id = ?
                ORDER BY sa.source ASC, sa.tournaments_count DESC
                """,
                (g["golden_id"],),
            ).fetchall()
            g["accounts"] = [_format_account(dict(l)) for l in links]
            results.append(g)
        return {"total": total, "offset": offset, "limit": limit, "items": results}
    finally:
        conn.close()


class SplitReq(BaseModel):
    account_uid: str
    reviewer: str = "web_user"


@app.post("/api/golden-players/split")
def api_split_account(req: SplitReq) -> dict[str, Any]:
    conn = get_connection(_db_path())
    try:
        return EntityResolutionEngine(conn).manual_split_account(req.account_uid, req.reviewer)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    finally:
        conn.close()


@app.post("/api/jobs/live-sync")
def api_trigger_live_sync(background_tasks: BackgroundTasks, days_back: int = Query(14, ge=1, le=90)) -> dict[str, Any]:
    if _bg_job_status["running"]:
        raise HTTPException(status_code=409, detail="Inne zadanie synchronizacji/ML już działa w tle.")

    def _run_job() -> None:
        _bg_job_status.update({"running": True, "last_job": "live_sync", "error": None})
        conn = get_connection(_db_path())
        try:
            repo = Repository(conn)
            engine = EntityResolutionEngine(conn)
            touched: set[str] = set()
            cs = CueScoreConnector(repo, on_account_callback=touched.add)
            pz = PZBilConnector(repo, on_account_callback=touched.add)

            async def _async_sync() -> dict[str, Any]:
                c_res = await cs.sync_recent_live(days_back=days_back)
                r_res = await pz.sync_rankings()
                t_res = await pz.sync_tournaments(max_pages=2, max_tournaments=25)
                return {"cuescore": c_res, "pzbil_rankings": r_res, "pzbil_tournaments": t_res}

            sync_out = asyncio.run(_async_sync())
            rebuild_account_features(conn, only_dirty=True)
            merged = 0
            for uid in touched:
                out = engine.resolve_account_live(uid)
                if out.get("action") == "merged":
                    merged += 1
            _bg_job_status["last_result"] = {**sync_out, "touched_accounts": len(touched), "live_merges": merged}
        except Exception as exc:
            _bg_job_status["error"] = str(exc)
        finally:
            conn.close()
            _bg_job_status["running"] = False

    background_tasks.add_task(_run_job)
    return {"status": "started", "job": "live_sync"}


@app.post("/api/jobs/retrain-and-resolve")
def api_trigger_retrain(background_tasks: BackgroundTasks) -> dict[str, Any]:
    if _bg_job_status["running"]:
        raise HTTPException(status_code=409, detail="Inne zadanie już działa w tle.")

    def _run_job() -> None:
        _bg_job_status.update({"running": True, "last_job": "retrain_and_resolve", "error": None})
        conn = get_connection(_db_path())
        try:
            rebuild_account_features(conn, only_dirty=False)
            em = train_splink_em_weights(conn)
            al = train_active_learning_model(conn)
            res = EntityResolutionEngine(conn).resolve_all_batch(rebuild_features=False)
            _bg_job_status["last_result"] = {"splink_em": em, "active_learning": al, "resolve": res}
        except Exception as exc:
            _bg_job_status["error"] = str(exc)
        finally:
            conn.close()
            _bg_job_status["running"] = False

    background_tasks.add_task(_run_job)
    return {"status": "started", "job": "retrain_and_resolve"}


def _format_account(acc: dict[str, Any]) -> dict[str, Any]:
    return {
        "account_uid": acc["account_uid"],
        "source": acc["source"],
        "source_id": acc["source_id"],
        "full_name": acc["full_name"],
        "url": acc.get("url", ""),
        "image_url": "" if acc.get("is_default_avatar") else acc.get("image_url", ""),
        "badge": acc.get("badge", ""),
        "country_code": acc.get("country_code", ""),
        "birth_year": acc.get("birth_year"),
        "license_no": acc.get("license_no", ""),
        "primary_club": acc.get("primary_club", ""),
        "primary_city": acc.get("primary_city", ""),
        "cities": json.loads(acc.get("cities_json") or "{}"),
        "clubs": json.loads(acc.get("clubs_json") or "[]"),
        "branches": json.loads(acc.get("branches_json") or "{}"),
        "categories": json.loads(acc.get("categories_json") or "[]"),
        "first_active_year": acc.get("first_active_year"),
        "last_active_year": acc.get("last_active_year"),
        "tournaments_count": acc.get("tournaments_count", 0),
        "matches_count": acc.get("matches_count", 0),
        "win_rate": acc.get("win_rate"),
        "elo_estimate": acc.get("elo_estimate"),
        "match_confidence": acc.get("match_confidence"),
        "link_method": acc.get("link_method"),
    }
