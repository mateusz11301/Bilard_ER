from __future__ import annotations

import asyncio
import calendar
import re
from collections.abc import Callable
from datetime import date, datetime, timedelta
from typing import Any

from bilard_er.config import SYNC_CONFIG
from bilard_er.connectors.http_client import PoliteAsyncClient
from bilard_er.db.repository import Repository
from bilard_er.normalization.geo import extract_city_from_text, normalize_city
from bilard_er.normalization.names import normalize_text

API = SYNC_CONFIG.cuescore_api_base
WEB = SYNC_CONFIG.cuescore_web_base
PL_COUNTRY_ID = str(SYNC_CONFIG.cuescore_poland_country_id)

_PLACEHOLDER_NAME_RE = re.compile(
    r"^(?:"
    r"wolny\s*los(?:\s*\d+)?|"
    r"bye(?:\s*\d+)?|"
    r"walkover(?:\s*\d+)?|"
    r"w\.?\s*o\.?(?:\s*\d+)?|"
    r"tbd(?:\s*\d+)?|"
    r"vacant(?:\s*\d+)?|"
    r"slot(?:\s*\d+)?|"
    r"brak(?:\s+gracza)?(?:\s*\d+)?|"
    r"gracz(?:\s*\d+)?|"
    r"player(?:\s*\d+)?|"
    r"[\W\d_]+"
    r")$",
    re.IGNORECASE,
)


def _map_branch(branch_val: Any, discipline: str = "", title: str = "") -> str:
    # CueScore branch IDs: 1 = American pool, 2 = Snooker, 3 = Carom, 4 = English pool / Heyball etc.
    txt = normalize_text(f"{discipline} {title}")
    if "heyball" in txt or "chinese" in txt:
        return "heyball"
    if "snooker" in txt or str(branch_val) == "2":
        return "snooker"
    if "carom" in txt or "karambol" in txt or "3-cushion" in txt or str(branch_val) == "3":
        return "carom"
    return "pool"


def _map_category(title: str) -> tuple[str, str]:
    t = normalize_text(title)
    gender = ""
    category = "open"
    if any(k in t for k in ("kobiet", "women", "ladies", "dziewcz", "juniorek")):
        gender = "F"
    if any(k in t for k in ("junior", "mlodzik", "u18", "u17", "u19", "uks")):
        category = "junior"
    elif any(k in t for k in ("senior", "oldboy", "55+", "45+", "40+")):
        category = "senior"
    elif any(k in t for k in ("amator", "amateur", "mpa")):
        category = "amator"
    elif any(k in t for k in ("niepelnosprawn", "wheelchair")):
        category = "disabled"
    elif gender == "F":
        category = "women"
    return category, gender


def _extract_date(iso_ts: str | None) -> str:
    if not iso_ts or len(iso_ts) < 10:
        return ""
    return iso_ts[:10]


def _month_windows(start_ym: str, end_ym: str) -> list[tuple[str, str]]:
    """Generate (YYYY-MM-01, YYYY-MM-last) monthly windows inclusive."""
    sy, sm = map(int, start_ym.split("-"))
    ey, em = map(int, end_ym.split("-"))
    windows: list[tuple[str, str]] = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        last_day = calendar.monthrange(y, m)[1]
        windows.append((f"{y:04d}-{m:02d}-01", f"{y:04d}-{m:02d}-{last_day:02d}"))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return windows


class CueScoreConnector:
    def __init__(self, repo: Repository, on_account_callback: Callable[[str], None] | None = None):
        self.repo = repo
        self.on_account_callback = on_account_callback

    async def discover_polish_events(
        self,
        start_date: str,
        end_date: str,
        event_types: tuple[str, ...] = ("tournaments", "leagues"),
        max_events: int | None = None,
    ) -> dict[str, int]:
        """
        Discover Polish tournaments & leagues on CueScore using date-sharded pagination
        with resumable SQLite checkpoints.
        """
        start_ym = start_date[:7]
        end_ym = end_date[:7]
        windows = _month_windows(start_ym, end_ym)
        discovered_count = 0

        async with PoliteAsyncClient(SYNC_CONFIG.cuescore_max_concurrency, SYNC_CONFIG.cuescore_rps) as client:
            for ev_type in event_types:
                for w_from, w_to in windows:
                    if max_events is not None and discovered_count >= max_events:
                        break
                    # Clamp window to requested [start_date, end_date]
                    q_from = max(w_from, start_date)
                    q_to = min(w_to, end_date)
                    offset = 0
                    while True:
                        params = [
                            ("offset", str(offset)),
                            ("from", q_from),
                            ("to", q_to),
                            ("type", ev_type),
                            ("country[]", PL_COUNTRY_ID),
                        ]
                        data = await client.get_json(f"{API}/tournaments/", params=params)
                        if not data or not isinstance(data, dict):
                            break
                        items = data.get("items") or []
                        if not items:
                            break
                        for item in items:
                            self._ingest_tournament_summary(item, ev_type)
                            discovered_count += 1
                            if max_events is not None and discovered_count >= max_events:
                                break
                        self.repo.conn.commit()
                        if max_events is not None and discovered_count >= max_events:
                            break
                        if not data.get("hasMore"):
                            break
                        next_off = data.get("nextOffset")
                        offset = int(next_off) if next_off is not None else offset + len(items)

                    self.repo.set_checkpoint(
                        f"cuescore:discover:{ev_type}",
                        f"{q_from}..{q_to}",
                        {"discovered_total": discovered_count},
                    )
                    self.repo.conn.commit()

        return {"events_discovered": discovered_count}

    async def sync_recent_live(self, days_back: int = 14) -> dict[str, int]:
        """Incremental live sync: fetch recent + currently relevant Polish tournaments and resolve details."""
        today = date.today()
        from_str = (today - timedelta(days=days_back)).isoformat()
        to_str = (today + timedelta(days=7)).isoformat()
        d_stats = await self.discover_polish_events(from_str, to_str)

        # Also pull 'relevant' feed to catch active multi-week leagues
        async with PoliteAsyncClient(SYNC_CONFIG.cuescore_max_concurrency, SYNC_CONFIG.cuescore_rps) as client:
            for ev_type in ("tournaments", "leagues"):
                data = await client.get_json(
                    f"{API}/tournaments/",
                    params=[("offset", "0"), ("view", "relevant"), ("type", ev_type), ("country[]", PL_COUNTRY_ID)],
                )
                if data and isinstance(data, dict):
                    for item in data.get("items") or []:
                        self._ingest_tournament_summary(item, ev_type)
            self.repo.conn.commit()

        # Re-fetch details for any recent tournament not yet fetched (or started in last 7 days)
        f_stats = await self.fetch_pending_tournament_details(limit=250, refetch_since=(today - timedelta(days=3)).isoformat())
        return {**d_stats, **f_stats}

    async def fetch_pending_tournament_details(
        self,
        limit: int = 500,
        fetch_matches: bool = True,
        refetch_since: str | None = None,
    ) -> dict[str, int]:
        """
        Fetch full tournament data (venues, participants, and matches) for CueScore tournaments
        that haven't been downloaded yet.
        """
        if refetch_since:
            rows = self.repo.conn.execute(
                """
                SELECT tournament_uid, source_id, name, start_date, branch, category
                FROM tournaments
                WHERE source='cuescore'
                  AND (participants_fetched=0 OR start_date >= ?)
                ORDER BY start_date DESC
                LIMIT ?
                """,
                (refetch_since, limit),
            ).fetchall()
        else:
            rows = self.repo.conn.execute(
                """
                SELECT tournament_uid, source_id, name, start_date, branch, category
                FROM tournaments
                WHERE source='cuescore' AND participants_fetched=0
                ORDER BY start_date DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        tournaments_processed = 0
        participants_seen = 0
        matches_added = 0
        touched_accounts: set[str] = set()

        async with PoliteAsyncClient(SYNC_CONFIG.cuescore_max_concurrency, SYNC_CONFIG.cuescore_rps) as client:
            async def _process_one(row: Any) -> None:
                nonlocal tournaments_processed, participants_seen, matches_added
                tid = row["source_id"]
                t_uid = row["tournament_uid"]

                # Fetch full tournament (includes venues + matches) AND participants list
                full_task = client.get_json(f"{API}/tournament/", params={"lang": "en", "id": tid}) if fetch_matches else asyncio.sleep(0, result=None)
                part_task = client.get_json(f"{API}/tournament/", params={"lang": "en", "participants": "", "id": tid})
                t_full, t_parts = await asyncio.gather(full_task, part_task)

                if not t_full and not t_parts:
                    self.repo.conn.execute(
                        "UPDATE tournaments SET participants_fetched=1, matches_fetched=1 WHERE tournament_uid=?",
                        (t_uid,),
                    )
                    return

                # Extract venue / city / GPS from full tournament payload
                t_city = ""
                t_lat: float | None = None
                t_lng: float | None = None
                venue_uid = ""
                t_date = row["start_date"] or ""
                t_name = row["name"] or ""
                t_branch = row["branch"] or "pool"
                t_cat = row["category"] or "open"
                gender_hint = "F" if t_cat == "women" else ""

                if isinstance(t_full, dict):
                    t_name = t_full.get("name") or t_name
                    t_date = _extract_date(t_full.get("starttime")) or t_date
                    t_branch = _map_branch(t_full.get("branch"), t_full.get("discipline", ""), t_name)
                    t_cat, gender_hint = _map_category(t_name)

                    venues = t_full.get("venues") or []
                    if isinstance(venues, list) and venues:
                        v0 = venues[0]
                        if isinstance(v0, dict) and v0.get("venueId"):
                            v_id = str(v0["venueId"])
                            v_name = v0.get("name") or ""
                            v_place = v0.get("placename") or ""
                            v_addr = v0.get("address") or ""
                            v_country = (v0.get("country") or {}).get("alpha3", "") if isinstance(v0.get("country"), dict) else ""
                            geo = extract_city_from_text(v_place)
                            if not geo.norm_city:
                                geo = extract_city_from_text(v_addr)
                            if not geo.norm_city:
                                geo = extract_city_from_text(v_name)
                            t_city, t_lat, t_lng = geo.norm_city, geo.lat, geo.lng
                            venue_uid = self.repo.upsert_venue_club(
                                source="cuescore",
                                source_id=v_id,
                                name=v_name,
                                norm_name=normalize_text(v_name),
                                city=v_place or t_city,
                                norm_city=t_city,
                                address=v_addr,
                                lat=t_lat,
                                lng=t_lng,
                                country_code=v_country,
                            )

                    if not t_city:
                        geo = extract_city_from_text(t_name)
                        t_city, t_lat, t_lng = geo.norm_city, geo.lat, geo.lng

                    self.repo.upsert_tournament(
                        source="cuescore",
                        source_id=tid,
                        name=t_name,
                        norm_name=normalize_text(t_name),
                        start_date=t_date,
                        end_date=_extract_date(t_full.get("stoptime")),
                        year=int(t_date[:4]) if len(t_date) >= 4 and t_date[:4].isdigit() else None,
                        discipline=t_full.get("discipline") or "",
                        branch=t_branch,
                        category=t_cat,
                        city=t_city,
                        norm_city=t_city,
                        lat=t_lat,
                        lng=t_lng,
                        venue_uid=venue_uid,
                        owner_name=(t_full.get("owner") or {}).get("name", "") if isinstance(t_full.get("owner"), dict) else "",
                        url=t_full.get("url") or "",
                        participants_fetched=1,
                        matches_fetched=1 if fetch_matches else 0,
                    )

                # Ingest participants
                participants_list = t_parts if isinstance(t_parts, list) else (t_parts.get("participants", []) if isinstance(t_parts, dict) else [])
                for p in participants_list:
                    uid = self._ingest_player_object(
                        p,
                        event_city=t_city,
                        event_lat=t_lat,
                        event_lng=t_lng,
                        gender_hint=gender_hint,
                        age_cat_hint=t_cat if t_cat in ("junior", "senior") else "",
                    )
                    if not uid:
                        continue
                    touched_accounts.add(uid)
                    self.repo.upsert_participation(
                        account_uid=uid,
                        tournament_uid=t_uid,
                        source="cuescore",
                        event_date=t_date,
                        club_name=self._extract_represents(p),
                        city=t_city,
                        norm_city=t_city,
                        lat=t_lat,
                        lng=t_lng,
                        category=t_cat,
                        branch=t_branch,
                    )
                    participants_seen += 1

                # Ingest matches (builds opponent graph & win-rate/Elo fingerprint + catches players missing from participants!)
                if isinstance(t_full, dict):
                    for m in t_full.get("matches") or []:
                        if not isinstance(m, dict):
                            continue
                        pa = m.get("playerA")
                        pb = m.get("playerB")
                        uid_a = self._ingest_player_object(pa, event_city=t_city, event_lat=t_lat, event_lng=t_lng, gender_hint=gender_hint)
                        uid_b = self._ingest_player_object(pb, event_city=t_city, event_lat=t_lat, event_lng=t_lng, gender_hint=gender_hint)
                        if uid_a:
                            touched_accounts.add(uid_a)
                            self.repo.upsert_participation(
                                account_uid=uid_a, tournament_uid=t_uid, source="cuescore",
                                event_date=t_date, city=t_city, norm_city=t_city, lat=t_lat, lng=t_lng,
                                category=t_cat, branch=t_branch,
                            )
                        if uid_b:
                            touched_accounts.add(uid_b)
                            self.repo.upsert_participation(
                                account_uid=uid_b, tournament_uid=t_uid, source="cuescore",
                                event_date=t_date, city=t_city, norm_city=t_city, lat=t_lat, lng=t_lng,
                                category=t_cat, branch=t_branch,
                            )
                        if uid_a and uid_b and m.get("matchId"):
                            sa = m.get("scoreA")
                            sb = m.get("scoreB")
                            sa_i = int(sa) if isinstance(sa, (int, float)) else None
                            sb_i = int(sb) if isinstance(sb, (int, float)) else None
                            winner = ""
                            if sa_i is not None and sb_i is not None and sa_i != sb_i:
                                winner = uid_a if sa_i > sb_i else uid_b
                            self.repo.upsert_match(
                                match_uid=f"cuescore:{m['matchId']}",
                                source="cuescore",
                                tournament_uid=t_uid,
                                match_date=_extract_date(m.get("starttime")) or t_date,
                                account_a_uid=uid_a,
                                account_b_uid=uid_b,
                                score_a=sa_i,
                                score_b=sb_i,
                                winner_uid=winner,
                                branch=t_branch,
                            )
                            matches_added += 1

                self.repo.conn.execute(
                    "UPDATE tournaments SET participants_fetched=1, matches_fetched=? WHERE tournament_uid=?",
                    (1 if fetch_matches else 0, t_uid),
                )
                tournaments_processed += 1

            for i in range(0, len(rows), 15):
                batch = rows[i : i + 15]
                await asyncio.gather(*[_process_one(r) for r in batch])
                self.repo.conn.commit()

        if self.on_account_callback:
            for uid in touched_accounts:
                self.on_account_callback(uid)

        return {
            "tournaments_processed": tournaments_processed,
            "participants_seen": participants_seen,
            "matches_added": matches_added,
            "unique_accounts_touched": len(touched_accounts),
        }

    async def lookup_unmatched_pzbil_players(self, limit: int = 200) -> dict[str, int]:
        """
        Query CueScore public player search for PZBil players who don't yet have a CueScore match.
        Catches Polish players who only played international tournaments or older events not yet backfilled.
        """
        rows = self.repo.conn.execute(
            """
            SELECT sa.account_uid, sa.full_name, sa.last_name
            FROM source_accounts sa
            LEFT JOIN identity_links il ON sa.account_uid = il.account_uid
            LEFT JOIN golden_players gp ON il.golden_id = gp.golden_id
            WHERE sa.source='pzbil'
              AND (gp.has_cuescore IS NULL OR gp.has_cuescore = 0)
            ORDER BY sa.tournaments_count DESC, sa.birth_year DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

        found_accounts = 0
        async with PoliteAsyncClient(SYNC_CONFIG.cuescore_max_concurrency, SYNC_CONFIG.cuescore_rps) as client:
            async def _search_one(r: Any) -> None:
                nonlocal found_accounts
                q = r["full_name"]
                if not q or len(q) < 4:
                    return
                data = await client.get_json(
                    f"{WEB}/ajax/api/get/search/",
                    params={"q": q, "type": "players", "offset": "0"},
                )
                if not data or not isinstance(data, dict):
                    return
                for item in (data.get("items") or [])[:10]:
                    uid = self._ingest_player_object(item)
                    if uid:
                        found_accounts += 1
                        if self.on_account_callback:
                            self.on_account_callback(uid)

            for i in range(0, len(rows), 20):
                await asyncio.gather(*[_search_one(r) for r in rows[i : i + 20]])
                self.repo.conn.commit()

        return {"pzbil_queried": len(rows), "cuescore_candidates_ingested": found_accounts}

    # ------------------------------------------------------------------
    # Internal JSON parsers
    # ------------------------------------------------------------------
    def _ingest_tournament_summary(self, item: dict[str, Any], ev_type: str) -> None:
        tid = item.get("tournamentId")
        if not tid:
            return
        name = item.get("name") or ""
        start_date = _extract_date(item.get("starttime"))
        end_date = _extract_date(item.get("stoptime"))
        year = int(start_date[:4]) if len(start_date) >= 4 and start_date[:4].isdigit() else None
        branch = _map_branch(item.get("branch"), item.get("discipline", ""), name)
        cat, _ = _map_category(name)
        geo = extract_city_from_text(name)
        owner = item.get("owner") or {}
        self.repo.upsert_tournament(
            source="cuescore",
            source_id=str(tid),
            name=name,
            norm_name=normalize_text(name),
            event_type="league" if ev_type == "leagues" else "tournament",
            start_date=start_date,
            end_date=end_date,
            year=year,
            discipline=item.get("discipline") or "",
            branch=branch,
            category=cat,
            city=geo.norm_city,
            norm_city=geo.norm_city,
            lat=geo.lat,
            lng=geo.lng,
            owner_name=owner.get("name", "") if isinstance(owner, dict) else "",
            url=item.get("url") or "",
        )

    def _extract_represents(self, p: dict[str, Any]) -> str:
        reps = p.get("represents")
        if isinstance(reps, list) and reps:
            first = reps[0]
            if isinstance(first, dict):
                return str(first.get("name") or "")
            return str(first)
        if isinstance(reps, dict):
            return str(reps.get("name") or "")
        return ""

    def _ingest_player_object(
        self,
        p: Any,
        *,
        event_city: str = "",
        event_lat: float | None = None,
        event_lng: float | None = None,
        gender_hint: str = "",
        age_cat_hint: str = "",
    ) -> str | None:
        if not isinstance(p, dict):
            return None
        pid = p.get("playerId")
        if not pid or int(pid) <= 0:
            return None
        name = (p.get("name") or "").strip()
        norm_name = normalize_text(name)
        if not norm_name or _PLACEHOLDER_NAME_RE.match(norm_name):
            return None

        country_obj = p.get("country")
        country_code = country_obj.get("alpha3", "") if isinstance(country_obj, dict) else ""
        lives_in = p.get("livesIn") if isinstance(p.get("livesIn"), dict) else {}
        lives_city_raw = lives_in.get("city") or ""
        geo = extract_city_from_text(lives_city_raw) if lives_city_raw else None
        norm_lives_city = geo.norm_city if (geo and geo.norm_city) else normalize_city(lives_city_raw)

        rep_club = self._extract_represents(p)
        city = norm_lives_city or event_city
        lat = (geo.lat if geo and geo.lat is not None else None) or event_lat
        lng = (geo.lng if geo and geo.lng is not None else None) or event_lng

        return self.repo.upsert_account(
            source="cuescore",
            source_id=str(pid),
            full_name=name,
            first_name=p.get("firstname") or "",
            last_name=p.get("lastname") or "",
            url=p.get("url") or "",
            image_url=p.get("image") or "",
            badge=p.get("badge") or "",
            country_code=country_code,
            lives_in_city=norm_lives_city,
            gender_hint=gender_hint,
            age_category_hint=age_cat_hint,
            primary_club=rep_club,
            primary_city=city,
            primary_lat=lat,
            primary_lng=lng,
            is_polish_scope=1,
        )
