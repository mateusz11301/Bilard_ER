from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from bilard_er.config import THRESHOLDS
from bilard_er.db.repository import ordered_pair, utc_now
from bilard_er.normalization.geo import haversine_km


@dataclass(frozen=True)
class ConstraintViolation:
    constraint_type: str  # 'CANNOT_LINK' | 'MUST_LINK'
    reason: str
    source: str


def mine_auto_cannot_links(conn: sqlite3.Connection) -> dict[str, int]:
    """
    Mine high-certainty CANNOT_LINK constraints from relational evidence:
      1. Same-source accounts appearing in the EXACT same tournament (or playing a match against each other)
         ONLY restricted to pairs sharing at least one blocking key (keeps table compact and fast!).
      2. Spatio-temporal impossibilities: accounts playing on the exact same calendar day > 140 km apart.
      3. Different birth years or different active PZBil license numbers among blocked candidates.
    """
    now = utc_now()
    counts = {"same_tournament": 0, "same_match": 0, "spatiotemporal": 0, "birth_year": 0, "license": 0}

    # 1. Played match against each other -> 100% different people!
    match_rows = conn.execute(
        "SELECT DISTINCT account_a_uid, account_b_uid, tournament_uid FROM matches WHERE account_a_uid != account_b_uid"
    ).fetchall()
    # Filter to blocked candidate pairs so we don't store millions of unrelated opponent pairs
    blocked_pairs = _get_all_blocked_pairs(conn)
    for r in match_rows:
        pair = ordered_pair(r["account_a_uid"], r["account_b_uid"])
        if pair in blocked_pairs:
            conn.execute(
                """
                INSERT OR IGNORE INTO pairwise_constraints
                (account_uid_a, account_uid_b, constraint_type, reason, source, created_at)
                VALUES (?, ?, 'CANNOT_LINK', ?, 'auto_same_match', ?)
                """,
                (pair[0], pair[1], f"Zagrały mecz przeciwko sobie w turnieju {r['tournament_uid']}", now),
            )
            counts["same_match"] += 1

    # 2. Same source in the exact same tournament (e.g. two CueScore IDs in the same tournament)
    # Check among blocked pairs
    tourn_map: dict[str, set[str]] = {}
    for r in conn.execute("SELECT account_uid, tournament_uid FROM participations WHERE source='cuescore'").fetchall():
        tourn_map.setdefault(r["account_uid"], set()).add(r["tournament_uid"])
    pz_tourn_map: dict[str, set[str]] = {}
    for r in conn.execute(
        """
        SELECT p.account_uid, p.tournament_uid
        FROM participations p
        JOIN tournaments t ON p.tournament_uid = t.tournament_uid
        WHERE p.source='pzbil' AND t.event_type='tournament'
        """
    ).fetchall():
        pz_tourn_map.setdefault(r["account_uid"], set()).add(r["tournament_uid"])

    # Clear stale auto_spatiotemporal constraints so improved tournament links/coords take effect (NEVER touch human constraints!)
    conn.execute("DELETE FROM pairwise_constraints WHERE source='auto_spatiotemporal'")

    # Load cross-platform linked tournaments (bidirectional) so the SAME event is never treated as a conflict!
    linked_tournaments: set[tuple[str, str]] = set()
    for r in conn.execute("SELECT pzbil_tournament_uid, cuescore_tournament_uid FROM tournament_links").fetchall():
        linked_tournaments.add((r["pzbil_tournament_uid"], r["cuescore_tournament_uid"]))
        linked_tournaments.add((r["cuescore_tournament_uid"], r["pzbil_tournament_uid"]))

    # Date + geo map for spatio-temporal check (strictly tournament venue coords, NOT home club coords or multi-month leagues!)
    date_geo_map: dict[str, dict[str, list[tuple[str, str, float, float]]]] = {}
    for r in conn.execute(
        """
        SELECT p.account_uid, p.tournament_uid, p.event_date,
               COALESCE(NULLIF(t.norm_city, ''), p.norm_city) AS ev_city,
               t.lat AS ev_lat, t.lng AS ev_lng
        FROM participations p
        JOIN tournaments t ON p.tournament_uid = t.tournament_uid
        WHERE length(p.event_date) = 10
          AND t.event_type = 'tournament'
          AND t.lat IS NOT NULL AND t.lng IS NOT NULL
        """
    ).fetchall():
        date_geo_map.setdefault(r["account_uid"], {}).setdefault(r["event_date"], []).append(
            (r["tournament_uid"], r["ev_city"], float(r["ev_lat"]), float(r["ev_lng"]))
        )

    # Account metadata map
    acc_meta = {
        r["account_uid"]: r
        for r in conn.execute(
            "SELECT account_uid, source, birth_year, license_no, categories_json FROM source_accounts"
        ).fetchall()
    }

    for a, b in blocked_pairs:
        ma = acc_meta.get(a)
        mb = acc_meta.get(b)
        if not ma or not mb:
            continue

        # Same-source same-tournament check
        if ma["source"] == mb["source"] == "cuescore":
            shared_t = tourn_map.get(a, set()) & tourn_map.get(b, set())
            if shared_t:
                tid = next(iter(shared_t))
                conn.execute(
                    """
                    INSERT OR IGNORE INTO pairwise_constraints
                    (account_uid_a, account_uid_b, constraint_type, reason, source, created_at)
                    VALUES (?, ?, 'CANNOT_LINK', ?, 'auto_same_tournament', ?)
                    """,
                    (a, b, f"Oba konta CueScore grały w tym samym turnieju ({tid})", now),
                )
                counts["same_tournament"] += 1
                continue
        elif ma["source"] == mb["source"] == "pzbil":
            shared_t = pz_tourn_map.get(a, set()) & pz_tourn_map.get(b, set())
            if shared_t:
                tid = next(iter(shared_t))
                conn.execute(
                    """
                    INSERT OR IGNORE INTO pairwise_constraints
                    (account_uid_a, account_uid_b, constraint_type, reason, source, created_at)
                    VALUES (?, ?, 'CANNOT_LINK', ?, 'auto_same_tournament', ?)
                    """,
                    (a, b, f"Oba profile PZBil wystąpiły w tym samym turnieju ({tid})", now),
                )
                counts["same_tournament"] += 1
                continue

        # Different birth years
        if ma["birth_year"] and mb["birth_year"] and ma["birth_year"] != mb["birth_year"]:
            conn.execute(
                """
                INSERT OR IGNORE INTO pairwise_constraints
                (account_uid_a, account_uid_b, constraint_type, reason, source, created_at)
                VALUES (?, ?, 'CANNOT_LINK', ?, 'auto_birth_year', ?)
                """,
                (a, b, f"Różny rok urodzenia ({ma['birth_year']} vs {mb['birth_year']})", now),
            )
            counts["birth_year"] += 1
            continue

        # Different active licenses
        if ma["license_no"] and mb["license_no"] and ma["license_no"] != mb["license_no"]:
            conn.execute(
                """
                INSERT OR IGNORE INTO pairwise_constraints
                (account_uid_a, account_uid_b, constraint_type, reason, source, created_at)
                VALUES (?, ?, 'CANNOT_LINK', ?, 'auto_license', ?)
                """,
                (a, b, f"Różne numery licencji PZBil ({ma['license_no']} vs {mb['license_no']})", now),
            )
            counts["license"] += 1
            continue

        # Spatio-temporal check: same exact day in two DIFFERENT unlinked tournaments > 140 km apart
        da = date_geo_map.get(a)
        db = date_geo_map.get(b)
        if da and db:
            common_dates = set(da.keys()) & set(db.keys())
            found_st = False
            for dt in common_dates:
                for t1, c1, lat1, lng1 in da[dt]:
                    for t2, c2, lat2, lng2 in db[dt]:
                        if t1 == t2 or (t1, t2) in linked_tournaments:
                            continue
                        dist = haversine_km(lat1, lng1, lat2, lng2)
                        if dist > THRESHOLDS.same_day_max_km:
                            conn.execute(
                                """
                                INSERT OR IGNORE INTO pairwise_constraints
                                (account_uid_a, account_uid_b, constraint_type, reason, source, created_at)
                                VALUES (?, ?, 'CANNOT_LINK', ?, 'auto_spatiotemporal', ?)
                                """,
                                (
                                    a,
                                    b,
                                    f"Konflikt czasowo-przestrzenny {dt}: {c1 or '?'} vs {c2 or '?'} ({int(dist)} km tego samego dnia)",
                                    now,
                                ),
                            )
                            counts["spatiotemporal"] += 1
                            found_st = True
                            break
                    if found_st:
                        break
                if found_st:
                    break

    conn.commit()
    return counts


def _get_all_blocked_pairs(conn: sqlite3.Connection) -> set[tuple[str, str]]:
    """Return all unique ordered candidate pairs sharing >=1 blocking key."""
    # Ignore super-massive blocks (>400 accounts) if any degenerate token exists
    rows = conn.execute(
        """
        WITH valid_blocks AS (
            SELECT block_type, block_key
            FROM blocking_index
            GROUP BY block_type, block_key
            HAVING COUNT(*) BETWEEN 2 AND 350
        )
        SELECT DISTINCT b1.account_uid AS a, b2.account_uid AS b
        FROM blocking_index b1
        JOIN valid_blocks vb
          ON b1.block_type = vb.block_type AND b1.block_key = vb.block_key
        JOIN blocking_index b2
          ON b1.block_type = b2.block_type
         AND b1.block_key = b2.block_key
         AND b1.account_uid < b2.account_uid
        """
    ).fetchall()
    return {(r["a"], r["b"]) for r in rows}


def check_pair_constraints(
    conn: sqlite3.Connection,
    acc_a: dict[str, Any],
    acc_b: dict[str, Any],
) -> ConstraintViolation | None:
    """
    Fast real-time constraint check for a single candidate pair (used in both online & batch resolution).
    Precedence:
      1. Explicit human MUST_LINK / CANNOT_LINK in `pairwise_constraints`
      2. Stored automatic CANNOT_LINK in `pairwise_constraints`
      3. Dynamic real-time checks (birth_year, license_no, age-category conflict, same-tournament, spatio-temporal)
    """
    a, b = ordered_pair(acc_a["account_uid"], acc_b["account_uid"])

    # 1. Check persisted constraints (human overrides take priority!)
    rows = conn.execute(
        """
        SELECT constraint_type, reason, source
        FROM pairwise_constraints
        WHERE account_uid_a=? AND account_uid_b=?
        ORDER BY CASE WHEN source='human' THEN 0 ELSE 1 END
        """,
        (a, b),
    ).fetchall()
    if rows:
        r0 = rows[0]
        return ConstraintViolation(r0["constraint_type"], r0["reason"], r0["source"])

    # 2. Dynamic birth year conflict
    by_a, by_b = acc_a.get("birth_year"), acc_b.get("birth_year")
    if by_a and by_b and int(by_a) != int(by_b):
        return ConstraintViolation("CANNOT_LINK", f"Różny rok urodzenia ({by_a} vs {by_b})", "auto_birth_year")

    # 3. Dynamic license conflict
    lic_a, lic_b = acc_a.get("license_no") or "", acc_b.get("license_no") or ""
    if lic_a and lic_b and lic_a != lic_b:
        return ConstraintViolation("CANNOT_LINK", f"Różne licencje PZBil ({lic_a} vs {lic_b})", "auto_license")

    # 4. Age-category impossibility (e.g. born <= 1995 playing in Junior 2024+, or born >= 1995 playing in Senior 55+ in 2026)
    for x, y in ((acc_a, acc_b), (acc_b, acc_a)):
        by = x.get("birth_year")
        if by:
            cats = set(json.loads(y.get("categories_json") or "[]"))
            last_yr = y.get("last_active_year") or 2026
            if "junior" in cats and (last_yr - int(by)) > 23 and (y.get("first_active_year") or last_yr) - int(by) > 21:
                return ConstraintViolation(
                    "CANNOT_LINK",
                    f"Konflikt wiekowy: rocznik {by} vs kategoria Junior w {last_yr}",
                    "auto_age_conflict",
                )
            if "senior" in cats and (last_yr - int(by)) < 36:
                return ConstraintViolation(
                    "CANNOT_LINK",
                    f"Konflikt wiekowy: rocznik {by} vs kategoria Senior w {last_yr}",
                    "auto_age_conflict",
                )

    # 5. Dynamic same-source same-tournament check (catches newly streamed tournaments immediately!)
    if acc_a["source"] == acc_b["source"]:
        shared = conn.execute(
            """
            SELECT p1.tournament_uid
            FROM participations p1
            JOIN participations p2 ON p1.tournament_uid = p2.tournament_uid
            JOIN tournaments t ON p1.tournament_uid = t.tournament_uid
            WHERE p1.account_uid=? AND p2.account_uid=?
              AND t.event_type IN ('tournament', 'league')
            LIMIT 1
            """,
            (a, b),
        ).fetchone()
        if shared:
            return ConstraintViolation(
                "CANNOT_LINK",
                f"Oba konta ({acc_a['source']}) grały w tym samym turnieju ({shared['tournament_uid']})",
                "auto_same_tournament",
            )

    # 6. Dynamic spatio-temporal same-day check (strictly unlinked tournaments using venue coords!)
    same_day = conn.execute(
        """
        SELECT p1.event_date,
               p1.tournament_uid AS t1, COALESCE(NULLIF(t1.norm_city, ''), p1.norm_city) AS c1, t1.lat AS lat1, t1.lng AS lng1,
               p2.tournament_uid AS t2, COALESCE(NULLIF(t2.norm_city, ''), p2.norm_city) AS c2, t2.lat AS lat2, t2.lng AS lng2
        FROM participations p1
        JOIN tournaments t1 ON p1.tournament_uid = t1.tournament_uid
        JOIN participations p2 ON p1.event_date = p2.event_date
        JOIN tournaments t2 ON p2.tournament_uid = t2.tournament_uid
        WHERE p1.account_uid=? AND p2.account_uid=?
          AND p1.tournament_uid != p2.tournament_uid
          AND t1.event_type = 'tournament' AND t2.event_type = 'tournament'
          AND length(p1.event_date) = 10
          AND t1.lat IS NOT NULL AND t2.lat IS NOT NULL
          AND NOT EXISTS (
              SELECT 1 FROM tournament_links tl
              WHERE (tl.pzbil_tournament_uid = p1.tournament_uid AND tl.cuescore_tournament_uid = p2.tournament_uid)
                 OR (tl.pzbil_tournament_uid = p2.tournament_uid AND tl.cuescore_tournament_uid = p1.tournament_uid)
          )
        """,
        (a, b),
    ).fetchall()
    for sd in same_day:
        dist = haversine_km(float(sd["lat1"]), float(sd["lng1"]), float(sd["lat2"]), float(sd["lng2"]))
        if dist > THRESHOLDS.same_day_max_km:
            return ConstraintViolation(
                "CANNOT_LINK",
                f"Konflikt czasowo-przestrzenny {sd['event_date']}: {sd['c1']} vs {sd['c2']} ({int(dist)} km)",
                "auto_spatiotemporal",
            )

    return None
