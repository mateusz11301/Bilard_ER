from __future__ import annotations

import json
import sqlite3
from collections import Counter

from bilard_er.normalization.geo import POLISH_CITIES, extract_city_from_text
from bilard_er.normalization.names import normalize_text


def refresh_name_frequencies(conn: sqlite3.Connection) -> int:
    """
    Compute token frequencies across all source accounts for Fellegi-Sunter
    term-frequency (TF) rarity weighting (e.g. 'Nowak' vs 'Szczakuła').
    """
    total = int(conn.execute("SELECT COUNT(*) FROM source_accounts").fetchone()[0])
    if total == 0:
        return 0

    conn.execute("DELETE FROM name_frequencies")
    fields = [
        ("norm_last", "norm_last"),
        ("canon_last", "canon_last"),
        ("norm_first", "norm_first"),
        ("first_group", "first_name_group"),
    ]
    denom = float(max(total, 2000))
    inserted = 0
    for field_type, col in fields:
        rows = conn.execute(
            f"SELECT {col} AS tok, COUNT(*) AS cnt FROM source_accounts WHERE length({col}) > 0 GROUP BY {col}"
        ).fetchall()
        conn.executemany(
            "INSERT INTO name_frequencies(field_type, token, doc_count, freq) VALUES (?, ?, ?, ?)",
            [(field_type, r["tok"], int(r["cnt"]), float(r["cnt"]) / denom) for r in rows],
        )
        inserted += len(rows)

    conn.commit()
    return inserted


def compute_elo_ratings(conn: sqlite3.Connection, k_factor: float = 24.0) -> dict[str, float]:
    """
    Compute a fast chronological Elo sporting fingerprint across all stored matches.
    Used as a soft behavioral signal to help distinguish players of vastly different skill levels.
    """
    rows = conn.execute(
        """
        SELECT account_a_uid, account_b_uid, winner_uid
        FROM matches
        WHERE length(winner_uid) > 0
        ORDER BY match_date ASC, match_uid ASC
        """
    ).fetchall()

    elo: dict[str, float] = {}
    for r in rows:
        a, b, w = r["account_a_uid"], r["account_b_uid"], r["winner_uid"]
        ra = elo.get(a, 1500.0)
        rb = elo.get(b, 1500.0)
        ea = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
        sa = 1.0 if w == a else 0.0
        elo[a] = ra + k_factor * (sa - ea)
        elo[b] = rb + k_factor * ((1.0 - sa) - (1.0 - ea))
    return elo


def rebuild_account_features(conn: sqlite3.Connection, only_dirty: bool = True) -> dict[str, int]:
    """
    Aggregate behavioral, geographic, club, venue, discipline, and sporting features
    for each source account into the Silver Feature Store (`source_accounts`).
    Works both incrementally (only_dirty=True) and in full batch mode.
    """
    if only_dirty:
        accounts = conn.execute(
            "SELECT * FROM source_accounts WHERE features_dirty=1"
        ).fetchall()
    else:
        accounts = conn.execute("SELECT * FROM source_accounts").fetchall()

    if not accounts:
        return {"accounts_updated": 0}

    elo_map = compute_elo_ratings(conn)

    # Pre-fetch tournament venue mapping
    tourn_venue = {
        r["tournament_uid"]: r["venue_uid"]
        for r in conn.execute("SELECT tournament_uid, venue_uid FROM tournaments WHERE length(venue_uid)>0").fetchall()
    }

    updated = 0
    for acc in accounts:
        uid = acc["account_uid"]
        parts = conn.execute(
            """
            SELECT tournament_uid, event_date, club_name, norm_city, lat, lng, category, branch
            FROM participations
            WHERE account_uid=?
            """,
            (uid,),
        ).fetchall()

        cities: Counter[str] = Counter()
        clubs: set[str] = set()
        venues: Counter[str] = Counter()
        branches: Counter[str] = Counter()
        categories: set[str] = set()
        years: list[int] = []
        lat_sum = 0.0
        lng_sum = 0.0
        geo_cnt = 0

        # Seed with profile-level info
        if acc["primary_club"]:
            nc = normalize_text(acc["primary_club"])
            if nc:
                clubs.add(nc)
        if acc["lives_in_city"]:
            cities[acc["lives_in_city"]] += 3  # self-declared home city gets extra weight
            if acc["lives_in_city"] in POLISH_CITIES:
                la, lo = POLISH_CITIES[acc["lives_in_city"]]
                lat_sum += la * 3
                lng_sum += lo * 3
                geo_cnt += 3
        elif acc["primary_city"]:
            cities[acc["primary_city"]] += 2
            if acc["primary_lat"] is not None and acc["primary_lng"] is not None:
                lat_sum += float(acc["primary_lat"]) * 2
                lng_sum += float(acc["primary_lng"]) * 2
                geo_cnt += 2

        if acc["age_category_hint"]:
            categories.add(acc["age_category_hint"])

        for p in parts:
            if p["club_name"]:
                nc = normalize_text(p["club_name"])
                if nc:
                    clubs.add(nc)
            c = p["norm_city"]
            if not c and p["club_name"]:
                c = extract_city_from_text(p["club_name"]).norm_city
            if c:
                cities[c] += 1
            if p["lat"] is not None and p["lng"] is not None:
                lat_sum += float(p["lat"])
                lng_sum += float(p["lng"])
                geo_cnt += 1
            elif c in POLISH_CITIES:
                la, lo = POLISH_CITIES[c]
                lat_sum += la
                lng_sum += lo
                geo_cnt += 1

            vuid = tourn_venue.get(p["tournament_uid"], "")
            if vuid:
                venues[vuid] += 1
            if p["branch"]:
                branches[p["branch"]] += 1
            if p["category"]:
                categories.add(p["category"])
            ed = p["event_date"] or ""
            if len(ed) >= 4 and ed[:4].isdigit():
                years.append(int(ed[:4]))

        # Match stats
        m_row = conn.execute(
            """
            SELECT COUNT(*) AS total,
                   SUM(CASE WHEN winner_uid = ? THEN 1 ELSE 0 END) AS wins
            FROM matches
            WHERE account_a_uid = ? OR account_b_uid = ?
            """,
            (uid, uid, uid),
        ).fetchone()
        m_total = int(m_row["total"] or 0)
        m_wins = int(m_row["wins"] or 0)
        win_rate = round(m_wins / m_total, 4) if m_total >= 3 else None

        primary_city = cities.most_common(1)[0][0] if cities else (acc["primary_city"] or "")
        primary_lat = round(lat_sum / geo_cnt, 5) if geo_cnt > 0 else acc["primary_lat"]
        primary_lng = round(lng_sum / geo_cnt, 5) if geo_cnt > 0 else acc["primary_lng"]
        if (primary_lat is None or primary_lng is None) and primary_city in POLISH_CITIES:
            primary_lat, primary_lng = POLISH_CITIES[primary_city]

        first_yr = min(years) if years else acc["license_year"]
        last_yr = max(years) if years else None
        elo_val = round(elo_map[uid], 1) if uid in elo_map else None

        conn.execute(
            """
            UPDATE source_accounts SET
                primary_city = ?,
                primary_lat = ?,
                primary_lng = ?,
                cities_json = ?,
                clubs_json = ?,
                venues_json = ?,
                branches_json = ?,
                categories_json = ?,
                first_active_year = ?,
                last_active_year = ?,
                tournaments_count = ?,
                matches_count = ?,
                wins_count = ?,
                win_rate = ?,
                elo_estimate = ?,
                features_dirty = 0
            WHERE account_uid = ?
            """,
            (
                primary_city,
                primary_lat,
                primary_lng,
                json.dumps(dict(cities.most_common(15)), ensure_ascii=False),
                json.dumps(sorted(clubs), ensure_ascii=False),
                json.dumps(dict(venues.most_common(20)), ensure_ascii=False),
                json.dumps(dict(branches), ensure_ascii=False),
                json.dumps(sorted(categories), ensure_ascii=False),
                first_yr,
                last_yr,
                len(parts),
                m_total,
                m_wins,
                win_rate,
                elo_val,
                uid,
            ),
        )
        updated += 1

    conn.commit()
    freq_count = refresh_name_frequencies(conn)
    return {"accounts_updated": updated, "name_freq_tokens": freq_count}
