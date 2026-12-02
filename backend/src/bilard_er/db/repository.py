from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

from bilard_er.config import THRESHOLDS
from bilard_er.normalization.names import (
    generate_blocking_keys,
    infer_gender_from_name,
    parse_and_normalize_name,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ordered_pair(uid_a: str, uid_b: str) -> tuple[str, str]:
    return (uid_a, uid_b) if uid_a < uid_b else (uid_b, uid_a)


def extract_image_token(image_url: str) -> tuple[str, int]:
    """Extract CueScore image filename token and whether it's the generic default avatar."""
    if not image_url:
        return "", 1
    clean = image_url.split("?")[0].rstrip("/")
    token = clean.rsplit("/", 1)[-1] if "/" in clean else clean
    is_default = 1 if (not token or THRESHOLDS.cuescore_default_avatar_token in token) else 0
    return token, is_default


class Repository:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    # ------------------------------------------------------------------
    # Bronze: raw payloads & checkpoints
    # ------------------------------------------------------------------
    def save_raw(self, source: str, entity_type: str, source_id: str, payload: Any) -> bool:
        """Upsert raw JSON payload; returns True if new or changed."""
        raw_str = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        h = hashlib.sha256(raw_str.encode("utf-8")).hexdigest()[:32]
        row = self.conn.execute(
            "SELECT payload_hash FROM raw_sources WHERE source=? AND entity_type=? AND source_id=?",
            (source, entity_type, str(source_id)),
        ).fetchone()
        if row and row["payload_hash"] == h:
            return False
        self.conn.execute(
            """
            INSERT INTO raw_sources(source, entity_type, source_id, payload_json, payload_hash, fetched_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(source, entity_type, source_id) DO UPDATE SET
                payload_json=excluded.payload_json,
                payload_hash=excluded.payload_hash,
                fetched_at=excluded.fetched_at
            """,
            (source, entity_type, str(source_id), raw_str, h, utc_now()),
        )
        return True

    def get_checkpoint(self, sync_key: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT sync_key, cursor, last_synced_at, meta_json FROM sync_checkpoints WHERE sync_key=?",
            (sync_key,),
        ).fetchone()
        if not row:
            return None
        return {
            "sync_key": row["sync_key"],
            "cursor": row["cursor"],
            "last_synced_at": row["last_synced_at"],
            "meta": json.loads(row["meta_json"]) if row["meta_json"] else {},
        }

    def set_checkpoint(self, sync_key: str, cursor: str, meta: dict[str, Any] | None = None) -> None:
        self.conn.execute(
            """
            INSERT INTO sync_checkpoints(sync_key, cursor, last_synced_at, meta_json)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(sync_key) DO UPDATE SET
                cursor=excluded.cursor,
                last_synced_at=excluded.last_synced_at,
                meta_json=excluded.meta_json
            """,
            (sync_key, cursor, utc_now(), json.dumps(meta or {}, ensure_ascii=False)),
        )

    # ------------------------------------------------------------------
    # Silver: accounts, blocking keys, venues/clubs, tournaments, matches
    # ------------------------------------------------------------------
    def upsert_account(
        self,
        *,
        source: str,
        source_id: str,
        full_name: str,
        first_name: str = "",
        last_name: str = "",
        url: str = "",
        image_url: str = "",
        badge: str = "",
        country_code: str = "",
        lives_in_city: str = "",
        birth_year: int | None = None,
        license_no: str = "",
        license_year: int | None = None,
        game_card_no: str = "",
        gender_hint: str = "",
        age_category_hint: str = "",
        primary_club: str = "",
        primary_city: str = "",
        primary_lat: float | None = None,
        primary_lng: float | None = None,
        is_polish_scope: int = 1,
    ) -> str:
        """Upsert a source account and refresh its multi-pass blocking index entries."""
        uid = f"{source}:{source_id}"
        parsed = parse_and_normalize_name(full_name, first_name, last_name)
        img_token, is_def_avatar = extract_image_token(image_url)
        inferred_gender = gender_hint or infer_gender_from_name(parsed.norm_first)
        now = utc_now()

        self.conn.execute(
            """
            INSERT INTO source_accounts (
                account_uid, source, source_id, full_name, first_name, last_name,
                url, image_url, image_token, is_default_avatar, badge, country_code,
                lives_in_city, birth_year, license_no, license_year, game_card_no,
                gender_hint, age_category_hint,
                norm_first, norm_last, norm_full, canon_first, canon_last, canon_full, first_name_group,
                primary_club, primary_city, primary_lat, primary_lng,
                is_polish_scope, features_dirty, updated_at
            ) VALUES (
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?,
                ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, 1, ?
            )
            ON CONFLICT(account_uid) DO UPDATE SET
                full_name = CASE WHEN length(excluded.full_name) > 0 THEN excluded.full_name ELSE source_accounts.full_name END,
                first_name = CASE WHEN length(excluded.first_name) > 0 THEN excluded.first_name ELSE source_accounts.first_name END,
                last_name = CASE WHEN length(excluded.last_name) > 0 THEN excluded.last_name ELSE source_accounts.last_name END,
                url = CASE WHEN length(excluded.url) > 0 THEN excluded.url ELSE source_accounts.url END,
                image_url = CASE WHEN excluded.is_default_avatar = 0 OR length(source_accounts.image_url) = 0 THEN excluded.image_url ELSE source_accounts.image_url END,
                image_token = CASE WHEN excluded.is_default_avatar = 0 OR length(source_accounts.image_token) = 0 THEN excluded.image_token ELSE source_accounts.image_token END,
                is_default_avatar = CASE WHEN excluded.is_default_avatar = 0 THEN 0 ELSE source_accounts.is_default_avatar END,
                badge = CASE WHEN length(excluded.badge) > 0 THEN excluded.badge ELSE source_accounts.badge END,
                country_code = CASE WHEN length(excluded.country_code) > 0 THEN excluded.country_code ELSE source_accounts.country_code END,
                lives_in_city = CASE WHEN length(excluded.lives_in_city) > 0 THEN excluded.lives_in_city ELSE source_accounts.lives_in_city END,
                birth_year = COALESCE(excluded.birth_year, source_accounts.birth_year),
                license_no = CASE WHEN length(excluded.license_no) > 0 THEN excluded.license_no ELSE source_accounts.license_no END,
                license_year = COALESCE(excluded.license_year, source_accounts.license_year),
                game_card_no = CASE WHEN length(excluded.game_card_no) > 0 THEN excluded.game_card_no ELSE source_accounts.game_card_no END,
                gender_hint = CASE WHEN length(excluded.gender_hint) > 0 THEN excluded.gender_hint ELSE source_accounts.gender_hint END,
                age_category_hint = CASE WHEN length(excluded.age_category_hint) > 0 THEN excluded.age_category_hint ELSE source_accounts.age_category_hint END,
                norm_first = excluded.norm_first,
                norm_last = excluded.norm_last,
                norm_full = excluded.norm_full,
                canon_first = excluded.canon_first,
                canon_last = excluded.canon_last,
                canon_full = excluded.canon_full,
                first_name_group = excluded.first_name_group,
                primary_club = CASE WHEN length(excluded.primary_club) > 0 THEN excluded.primary_club ELSE source_accounts.primary_club END,
                primary_city = CASE WHEN length(excluded.primary_city) > 0 THEN excluded.primary_city ELSE source_accounts.primary_city END,
                primary_lat = COALESCE(excluded.primary_lat, source_accounts.primary_lat),
                primary_lng = COALESCE(excluded.primary_lng, source_accounts.primary_lng),
                is_polish_scope = MAX(source_accounts.is_polish_scope, excluded.is_polish_scope),
                features_dirty = 1,
                updated_at = excluded.updated_at
            """,
            (
                uid, source, str(source_id), parsed.full_name, parsed.first_name, parsed.last_name,
                url, image_url, img_token, is_def_avatar, badge, country_code,
                lives_in_city, birth_year, license_no, license_year, game_card_no,
                inferred_gender, age_category_hint,
                parsed.norm_first, parsed.norm_last, parsed.norm_full,
                parsed.canon_first, parsed.canon_last, parsed.canon_full, parsed.first_group,
                primary_club, primary_city, primary_lat, primary_lng,
                is_polish_scope, now,
            ),
        )

        # Refresh blocking keys for O(1) candidate lookup
        self.conn.execute("DELETE FROM blocking_index WHERE account_uid=?", (uid,))
        bkeys = generate_blocking_keys(parsed)
        if bkeys:
            self.conn.executemany(
                "INSERT OR IGNORE INTO blocking_index(block_type, block_key, account_uid) VALUES (?, ?, ?)",
                [(bt, bk, uid) for bt, bk in bkeys],
            )
        return uid

    def upsert_venue_club(
        self,
        *,
        source: str,
        source_id: str,
        name: str,
        norm_name: str,
        city: str = "",
        norm_city: str = "",
        postcode: str = "",
        address: str = "",
        lat: float | None = None,
        lng: float | None = None,
        country_code: str = "",
    ) -> str:
        uid = f"{source}:{source_id}"
        self.conn.execute(
            """
            INSERT INTO venues_clubs (
                venue_uid, source, source_id, name, norm_name, city, norm_city,
                postcode, address, lat, lng, country_code, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(venue_uid) DO UPDATE SET
                name=excluded.name,
                norm_name=excluded.norm_name,
                city=CASE WHEN length(excluded.city)>0 THEN excluded.city ELSE venues_clubs.city END,
                norm_city=CASE WHEN length(excluded.norm_city)>0 THEN excluded.norm_city ELSE venues_clubs.norm_city END,
                postcode=CASE WHEN length(excluded.postcode)>0 THEN excluded.postcode ELSE venues_clubs.postcode END,
                address=CASE WHEN length(excluded.address)>0 THEN excluded.address ELSE venues_clubs.address END,
                lat=COALESCE(excluded.lat, venues_clubs.lat),
                lng=COALESCE(excluded.lng, venues_clubs.lng),
                country_code=CASE WHEN length(excluded.country_code)>0 THEN excluded.country_code ELSE venues_clubs.country_code END,
                updated_at=excluded.updated_at
            """,
            (uid, source, str(source_id), name, norm_name, city, norm_city, postcode, address, lat, lng, country_code, utc_now()),
        )
        return uid

    def upsert_tournament(
        self,
        *,
        source: str,
        source_id: str,
        name: str,
        norm_name: str,
        event_type: str = "tournament",
        start_date: str = "",
        end_date: str = "",
        year: int | None = None,
        discipline: str = "",
        branch: str = "",
        category: str = "",
        city: str = "",
        norm_city: str = "",
        lat: float | None = None,
        lng: float | None = None,
        venue_uid: str = "",
        owner_name: str = "",
        url: str = "",
        participants_fetched: int | None = None,
        matches_fetched: int | None = None,
    ) -> str:
        uid = f"{source}:{source_id}"
        self.conn.execute(
            """
            INSERT INTO tournaments (
                tournament_uid, source, source_id, name, norm_name, event_type,
                start_date, end_date, year, discipline, branch, category,
                city, norm_city, lat, lng, venue_uid, owner_name, url,
                participants_fetched, matches_fetched, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(tournament_uid) DO UPDATE SET
                name=excluded.name,
                norm_name=excluded.norm_name,
                start_date=CASE WHEN length(excluded.start_date)>0 THEN excluded.start_date ELSE tournaments.start_date END,
                end_date=CASE WHEN length(excluded.end_date)>0 THEN excluded.end_date ELSE tournaments.end_date END,
                year=COALESCE(excluded.year, tournaments.year),
                discipline=CASE WHEN length(excluded.discipline)>0 THEN excluded.discipline ELSE tournaments.discipline END,
                branch=CASE WHEN length(excluded.branch)>0 THEN excluded.branch ELSE tournaments.branch END,
                category=CASE WHEN length(excluded.category)>0 THEN excluded.category ELSE tournaments.category END,
                city=CASE WHEN length(excluded.city)>0 THEN excluded.city ELSE tournaments.city END,
                norm_city=CASE WHEN length(excluded.norm_city)>0 THEN excluded.norm_city ELSE tournaments.norm_city END,
                lat=COALESCE(excluded.lat, tournaments.lat),
                lng=COALESCE(excluded.lng, tournaments.lng),
                venue_uid=CASE WHEN length(excluded.venue_uid)>0 THEN excluded.venue_uid ELSE tournaments.venue_uid END,
                owner_name=CASE WHEN length(excluded.owner_name)>0 THEN excluded.owner_name ELSE tournaments.owner_name END,
                url=CASE WHEN length(excluded.url)>0 THEN excluded.url ELSE tournaments.url END,
                participants_fetched=COALESCE(?, tournaments.participants_fetched),
                matches_fetched=COALESCE(?, tournaments.matches_fetched),
                updated_at=excluded.updated_at
            """,
            (
                uid, source, str(source_id), name, norm_name, event_type,
                start_date, end_date, year, discipline, branch, category,
                city, norm_city, lat, lng, venue_uid, owner_name, url,
                participants_fetched or 0, matches_fetched or 0, utc_now(),
                participants_fetched, matches_fetched,
            ),
        )
        return uid

    def upsert_participation(
        self,
        *,
        account_uid: str,
        tournament_uid: str,
        source: str,
        event_date: str = "",
        club_name: str = "",
        city: str = "",
        norm_city: str = "",
        lat: float | None = None,
        lng: float | None = None,
        category: str = "",
        branch: str = "",
        place: int | None = None,
        points: float | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO participations (
                account_uid, tournament_uid, source, event_date, club_name,
                city, norm_city, lat, lng, category, branch, place, points
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(account_uid, tournament_uid) DO UPDATE SET
                event_date=CASE WHEN length(excluded.event_date)>0 THEN excluded.event_date ELSE participations.event_date END,
                club_name=CASE WHEN length(excluded.club_name)>0 THEN excluded.club_name ELSE participations.club_name END,
                city=CASE WHEN length(excluded.city)>0 THEN excluded.city ELSE participations.city END,
                norm_city=CASE WHEN length(excluded.norm_city)>0 THEN excluded.norm_city ELSE participations.norm_city END,
                lat=COALESCE(excluded.lat, participations.lat),
                lng=COALESCE(excluded.lng, participations.lng),
                category=CASE WHEN length(excluded.category)>0 THEN excluded.category ELSE participations.category END,
                branch=CASE WHEN length(excluded.branch)>0 THEN excluded.branch ELSE participations.branch END,
                place=COALESCE(excluded.place, participations.place),
                points=COALESCE(excluded.points, participations.points)
            """,
            (
                account_uid, tournament_uid, source, event_date, club_name,
                city, norm_city, lat, lng, category, branch, place, points,
            ),
        )
        self.conn.execute(
            "UPDATE source_accounts SET features_dirty=1 WHERE account_uid=?",
            (account_uid,),
        )

    def upsert_match(
        self,
        *,
        match_uid: str,
        source: str,
        tournament_uid: str,
        match_date: str,
        account_a_uid: str,
        account_b_uid: str,
        score_a: int | None,
        score_b: int | None,
        winner_uid: str = "",
        branch: str = "",
    ) -> None:
        if not account_a_uid or not account_b_uid or account_a_uid == account_b_uid:
            return
        self.conn.execute(
            """
            INSERT INTO matches (
                match_uid, source, tournament_uid, match_date,
                account_a_uid, account_b_uid, score_a, score_b, winner_uid, branch
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(match_uid) DO UPDATE SET
                score_a=COALESCE(excluded.score_a, matches.score_a),
                score_b=COALESCE(excluded.score_b, matches.score_b),
                winner_uid=CASE WHEN length(excluded.winner_uid)>0 THEN excluded.winner_uid ELSE matches.winner_uid END
            """,
            (match_uid, source, tournament_uid, match_date, account_a_uid, account_b_uid, score_a, score_b, winner_uid, branch),
        )

    # ------------------------------------------------------------------
    # Constraints, Audit & Candidate Lookup
    # ------------------------------------------------------------------
    def add_constraint(
        self,
        uid_a: str,
        uid_b: str,
        constraint_type: str,
        reason: str,
        source: str,
    ) -> None:
        if uid_a == uid_b:
            return
        a, b = ordered_pair(uid_a, uid_b)
        self.conn.execute(
            """
            INSERT OR REPLACE INTO pairwise_constraints (
                account_uid_a, account_uid_b, constraint_type, reason, source, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (a, b, constraint_type, reason, source, utc_now()),
        )

    def get_candidates_for_account(self, account_uid: str, max_candidates: int = 80) -> list[str]:
        """O(1) indexed multi-pass blocking lookup for real-time online resolution."""
        rows = self.conn.execute(
            """
            SELECT b2.account_uid, COUNT(*) AS shared_blocks
            FROM blocking_index b1
            JOIN blocking_index b2
              ON b1.block_type = b2.block_type
             AND b1.block_key = b2.block_key
            WHERE b1.account_uid = ?
              AND b2.account_uid != ?
            GROUP BY b2.account_uid
            ORDER BY shared_blocks DESC
            LIMIT ?
            """,
            (account_uid, account_uid, max_candidates),
        ).fetchall()
        return [r["account_uid"] for r in rows]

    def log_audit(self, action: str, golden_id: str, details: dict[str, Any]) -> None:
        self.conn.execute(
            "INSERT INTO merge_audit_log(action, golden_id, details_json, created_at) VALUES (?, ?, ?, ?)",
            (action, golden_id, json.dumps(details, ensure_ascii=False), utc_now()),
        )

    def get_stats(self) -> dict[str, Any]:
        def scalar(sql: str) -> int:
            return int(self.conn.execute(sql).fetchone()[0])

        return {
            "total_accounts": scalar("SELECT COUNT(*) FROM source_accounts"),
            "pzbil_accounts": scalar("SELECT COUNT(*) FROM source_accounts WHERE source='pzbil'"),
            "cuescore_accounts": scalar("SELECT COUNT(*) FROM source_accounts WHERE source='cuescore'"),
            "cuescore_unverified": scalar("SELECT COUNT(*) FROM source_accounts WHERE source='cuescore' AND badge='unverified'"),
            "golden_players": scalar("SELECT COUNT(*) FROM golden_players"),
            "merged_multi_account_players": scalar("SELECT COUNT(*) FROM golden_players WHERE accounts_count > 1"),
            "cross_platform_players": scalar("SELECT COUNT(*) FROM golden_players WHERE has_pzbil=1 AND has_cuescore=1"),
            "tournaments_total": scalar("SELECT COUNT(*) FROM tournaments"),
            "tournament_links": scalar("SELECT COUNT(*) FROM tournament_links"),
            "participations_total": scalar("SELECT COUNT(*) FROM participations"),
            "matches_total": scalar("SELECT COUNT(*) FROM matches"),
            "cannot_link_constraints": scalar("SELECT COUNT(*) FROM pairwise_constraints WHERE constraint_type='CANNOT_LINK'"),
            "must_link_constraints": scalar("SELECT COUNT(*) FROM pairwise_constraints WHERE constraint_type='MUST_LINK'"),
            "review_pending": scalar("SELECT COUNT(*) FROM review_queue WHERE status='pending'"),
            "review_decided": scalar("SELECT COUNT(*) FROM review_queue WHERE status != 'pending'"),
            "ml_labels": scalar("SELECT COUNT(*) FROM ml_training_labels"),
        }
