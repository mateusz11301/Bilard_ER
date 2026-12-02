from __future__ import annotations

import hashlib
import sqlite3
from typing import Any

from bilard_er.db.repository import utc_now

POLISH_DIACRITICS = set("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ")


def _diacritic_score(name: str) -> int:
    return sum(1 for ch in (name or "") if ch in POLISH_DIACRITICS)


def _deterministic_golden_id(member_uids: set[str]) -> str:
    """Stable Golden ID derived from sorted member UIDs (or preserved on incremental attach)."""
    key = "|".join(sorted(member_uids))
    return "gp_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def select_golden_attributes(accounts: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Survivorship rules for building the Golden Record from a cluster of merged source accounts:
      - Name: prefer PZBil official (or CueScore claimed) with Polish diacritics & completeness.
      - Birth year & License: authoritative from PZBil.
      - Image: non-default avatar from claimed CueScore account.
      - Primary club/city: most active / PZBil official club & most frequent city.
      - Elo: highest-sample-size Elo estimate.
    """
    def name_rank(a: dict[str, Any]) -> tuple[int, int, int, int]:
        src_prio = 3 if a["source"] == "pzbil" else (2 if a.get("badge") == "claimed" else 1)
        diac = _diacritic_score(a.get("full_name") or "")
        has_both = 1 if (a.get("first_name") and a.get("last_name")) else 0
        t_cnt = int(a.get("tournaments_count") or 0)
        return (src_prio, 1 if diac > 0 else 0, has_both, t_cnt)

    best_name_acc = max(accounts, key=name_rank)

    # Authoritative birth year & license from PZBil
    birth_year = next((a["birth_year"] for a in accounts if a.get("birth_year")), None)
    license_no = next((a["license_no"] for a in accounts if a.get("license_no")), "")

    # Best avatar (non-default claimed CueScore first)
    img_candidates = [a for a in accounts if a.get("is_default_avatar") == 0 and a.get("image_url")]
    img_candidates.sort(key=lambda a: (1 if a.get("badge") == "claimed" else 0, int(a.get("tournaments_count") or 0)), reverse=True)
    image_url = img_candidates[0]["image_url"] if img_candidates else ""

    # Primary club (prefer PZBil official club, else non-empty)
    pz_clubs = [a["primary_club"] for a in accounts if a["source"] == "pzbil" and a.get("primary_club")]
    other_clubs = [a["primary_club"] for a in accounts if a.get("primary_club")]
    primary_club = pz_clubs[0] if pz_clubs else (other_clubs[0] if other_clubs else "")

    # Primary city (most tournaments / PZBil)
    city_cands = [a for a in accounts if a.get("primary_city")]
    city_cands.sort(key=lambda a: (int(a.get("tournaments_count") or 0), 1 if a["source"] == "pzbil" else 0), reverse=True)
    primary_city = city_cands[0]["primary_city"] if city_cands else ""

    # Gender hint
    genders = [a["gender_hint"] for a in accounts if a.get("gender_hint")]
    gender_hint = genders[0] if genders else ""

    # Elo from account with most matches
    elo_cands = [a for a in accounts if a.get("elo_estimate") is not None]
    elo_cands.sort(key=lambda a: int(a.get("matches_count") or 0), reverse=True)
    elo_estimate = elo_cands[0]["elo_estimate"] if elo_cands else None

    tournaments_total = sum(int(a.get("tournaments_count") or 0) for a in accounts)
    has_pzbil = 1 if any(a["source"] == "pzbil" for a in accounts) else 0
    has_cuescore = 1 if any(a["source"] == "cuescore" for a in accounts) else 0

    return {
        "canonical_name": best_name_acc["full_name"],
        "first_name": best_name_acc.get("first_name") or "",
        "last_name": best_name_acc.get("last_name") or "",
        "birth_year": birth_year,
        "license_no": license_no,
        "primary_club": primary_club,
        "primary_city": primary_city,
        "country_code": "POL",
        "image_url": image_url,
        "gender_hint": gender_hint,
        "elo_estimate": elo_estimate,
        "tournaments_total": tournaments_total,
        "accounts_count": len(accounts),
        "has_pzbil": has_pzbil,
        "has_cuescore": has_cuescore,
    }


def upsert_golden_cluster(
    conn: sqlite3.Connection,
    member_uids: set[str],
    *,
    golden_id: str | None = None,
    confidence_map: dict[str, tuple[float, str]] | None = None,
) -> str:
    """Create or update a golden_players record and its identity_links crosswalk entries."""
    placeholders = ",".join("?" for _ in member_uids)
    rows = conn.execute(
        f"SELECT * FROM source_accounts WHERE account_uid IN ({placeholders})",
        tuple(member_uids),
    ).fetchall()
    accounts = [dict(r) for r in rows]
    if not accounts:
        raise ValueError("Empty member cluster")

    gid = golden_id or _deterministic_golden_id(member_uids)
    attrs = select_golden_attributes(accounts)
    now = utc_now()

    conn.execute(
        """
        INSERT INTO golden_players (
            golden_id, canonical_name, first_name, last_name, birth_year, license_no,
            primary_club, primary_city, country_code, image_url, gender_hint,
            elo_estimate, tournaments_total, accounts_count, has_pzbil, has_cuescore,
            created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(golden_id) DO UPDATE SET
            canonical_name=excluded.canonical_name,
            first_name=excluded.first_name,
            last_name=excluded.last_name,
            birth_year=excluded.birth_year,
            license_no=excluded.license_no,
            primary_club=excluded.primary_club,
            primary_city=excluded.primary_city,
            image_url=excluded.image_url,
            gender_hint=excluded.gender_hint,
            elo_estimate=excluded.elo_estimate,
            tournaments_total=excluded.tournaments_total,
            accounts_count=excluded.accounts_count,
            has_pzbil=excluded.has_pzbil,
            has_cuescore=excluded.has_cuescore,
            updated_at=excluded.updated_at
        """,
        (
            gid, attrs["canonical_name"], attrs["first_name"], attrs["last_name"],
            attrs["birth_year"], attrs["license_no"], attrs["primary_club"], attrs["primary_city"],
            attrs["country_code"], attrs["image_url"], attrs["gender_hint"], attrs["elo_estimate"],
            attrs["tournaments_total"], attrs["accounts_count"], attrs["has_pzbil"], attrs["has_cuescore"],
            now, now,
        ),
    )

    cmap = confidence_map or {}
    for uid in member_uids:
        conf, method = cmap.get(uid, (1.0, "seed"))
        conn.execute(
            """
            INSERT INTO identity_links(account_uid, golden_id, match_confidence, link_method, linked_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(account_uid) DO UPDATE SET
                golden_id=excluded.golden_id,
                match_confidence=excluded.match_confidence,
                link_method=excluded.link_method,
                linked_at=excluded.linked_at
            """,
            (uid, gid, conf, method, now),
        )
    return gid
