from __future__ import annotations

import sqlite3
from datetime import date

from rapidfuzz import fuzz

from bilard_er.db.repository import utc_now


def _parse_date(d: str) -> date | None:
    if not d or len(d) < 10:
        return None
    try:
        return date.fromisoformat(d[:10])
    except ValueError:
        return None


def match_cross_platform_tournaments(conn: sqlite3.Connection, max_day_diff: int = 4, min_sim: float = 0.68) -> int:
    """
    Link tournaments that exist on BOTH PZBil and CueScore (e.g. Mistrzostwa Polski,
    MPA Amatorów, Heyball Polska, Grand Prix Polski).
    Sharing a linked tournament is a gold-standard cross-platform identity bridge!
    """
    pz_rows = conn.execute(
        """
        SELECT tournament_uid, name, norm_name, start_date, discipline, branch, norm_city
        FROM tournaments
        WHERE source='pzbil' AND event_type='tournament' AND length(start_date) >= 10
        """
    ).fetchall()
    cs_rows = conn.execute(
        """
        SELECT tournament_uid, name, norm_name, start_date, discipline, branch, norm_city
        FROM tournaments
        WHERE source='cuescore' AND length(start_date) >= 10
        """
    ).fetchall()

    # Index CueScore tournaments by year-month for fast comparison
    cs_by_ym: dict[str, list[tuple[sqlite3.Row, date]]] = {}
    for r in cs_rows:
        dt = _parse_date(r["start_date"])
        if not dt:
            continue
        ym = f"{dt.year:04d}-{dt.month:02d}"
        cs_by_ym.setdefault(ym, []).append((r, dt))

    linked = 0
    now = utc_now()
    for pr in pz_rows:
        pdt = _parse_date(pr["start_date"])
        if not pdt:
            continue
        # Check same month and adjacent months (in case of month boundary)
        candidate_yms = {f"{pdt.year:04d}-{pdt.month:02d}"}
        if pdt.day <= max_day_diff:
            prev_m = pdt.month - 1 or 12
            prev_y = pdt.year - (1 if pdt.month == 1 else 0)
            candidate_yms.add(f"{prev_y:04d}-{prev_m:02d}")
        if pdt.day >= 26:
            next_m = (pdt.month % 12) + 1
            next_y = pdt.year + (1 if pdt.month == 12 else 0)
            candidate_yms.add(f"{next_y:04d}-{next_m:02d}")

        for ym in candidate_yms:
            for cr, cdt in cs_by_ym.get(ym, []):
                diff = abs((pdt - cdt).days)
                if diff > max_day_diff:
                    continue
                if pr["branch"] and cr["branch"] and pr["branch"] != cr["branch"]:
                    continue
                sim = fuzz.token_set_ratio(pr["norm_name"], cr["norm_name"]) / 100.0
                # Boost if same city
                if pr["norm_city"] and cr["norm_city"] and pr["norm_city"] == cr["norm_city"]:
                    sim = min(1.0, sim + 0.08)
                if sim >= min_sim:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO tournament_links(
                            pzbil_tournament_uid, cuescore_tournament_uid, similarity, date_diff_days, created_at
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (pr["tournament_uid"], cr["tournament_uid"], round(sim, 4), diff, now),
                    )
                    linked += 1

    conn.commit()
    return linked
