from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from typing import Any
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from bilard_er.config import SYNC_CONFIG
from bilard_er.connectors.http_client import PoliteAsyncClient
from bilard_er.db.repository import Repository
from bilard_er.normalization.geo import extract_city_from_text
from bilard_er.normalization.names import is_non_individual_name, normalize_text

BASE = SYNC_CONFIG.pzbil_base

RANKING_SLUGS: list[tuple[str, str, str, str]] = [
    # (slug, category, gender_hint, branch)
    ("open-season", "open", "", "pool"),
    ("women-season", "women", "F", "pool"),
    ("junior-tour-boys-open-season", "junior", "M", "pool"),
    ("junior-tour-girls-open-season", "junior", "F", "pool"),
    ("senior-open-season", "senior", "", "pool"),
    ("heyball-men-season", "open", "M", "heyball"),
    ("heyball-women-season", "women", "F", "heyball"),
]


def _infer_category_from_title(title: str) -> tuple[str, str]:
    """Return (category, gender_hint) from Polish tournament title."""
    t = normalize_text(title)
    gender = ""
    category = "open"
    if any(k in t for k in ("kobiet", "juniorek", "dziewcz", "ppk")):
        gender = "F"
    if any(k in t for k in ("junior", "mlodzik", "uczniow", "uks", "juniorek")):
        category = "junior"
    elif any(k in t for k in ("senior", "oldboy", "55+")):
        category = "senior"
    elif "amator" in t or "mpa" in t:
        category = "amator"
    elif "niepelnosprawn" in t:
        category = "disabled"
    elif gender == "F":
        category = "women"
    return category, gender


def _infer_branch_from_text(text: str) -> tuple[str, str]:
    t = normalize_text(text)
    if "snooker" in t:
        return "snooker", "snooker"
    if "karambol" in t or "3 band" in t or "carom" in t:
        return "carom", "carom"
    if "heyball" in t:
        return "heyball", "heyball"
    for disc in ("8 bil", "9 bil", "10 bil", "14 1", "8-bil", "9-bil", "10-bil"):
        if disc.replace("-", " ") in t:
            return "pool", disc.replace(" ", "-")
    return "pool", ""


def _parse_int(val: str) -> int | None:
    m = re.search(r"\d+", val or "")
    return int(m.group(0)) if m else None


class PZBilConnector:
    def __init__(self, repo: Repository, on_account_callback: Callable[[str], None] | None = None):
        self.repo = repo
        self.on_account_callback = on_account_callback
        self._club_city_cache: dict[str, tuple[str, float | None, float | None]] = {}

    def _load_club_cache(self) -> None:
        rows = self.repo.conn.execute(
            "SELECT source_id, name, norm_city, lat, lng FROM venues_clubs WHERE source='pzbil'"
        ).fetchall()
        for r in rows:
            self._club_city_cache[r["source_id"]] = (r["norm_city"], r["lat"], r["lng"])
            if r["name"]:
                self._club_city_cache[normalize_text(r["name"])] = (r["norm_city"], r["lat"], r["lng"])

    def _resolve_club_geo(self, club_id: str, club_name: str) -> tuple[str, float | None, float | None]:
        if club_id and club_id in self._club_city_cache:
            return self._club_city_cache[club_id]
        nclub = normalize_text(club_name)
        if nclub and nclub in self._club_city_cache:
            return self._club_city_cache[nclub]
        geo = extract_city_from_text(club_name)
        return geo.norm_city, geo.lat, geo.lng

    async def sync_clubs(self, max_pages: int = 50, fetch_details: bool = True) -> dict[str, int]:
        """Fetch PZBil clubs directory and club detail pages (postal addresses & cities)."""
        clubs_found: list[tuple[str, str, str]] = []  # (club_id, name, href)
        async with PoliteAsyncClient(SYNC_CONFIG.pzbil_max_concurrency, SYNC_CONFIG.pzbil_rps) as client:
            for page in range(1, max_pages + 1):
                html = await client.get_text(f"{BASE}/kluby", params={"page": page})
                if not html:
                    break
                soup = BeautifulSoup(html, "lxml")
                page_clubs = []
                seen_page: set[str] = set()
                for a in soup.select('a[href*="/kluby/"]'):
                    href = a.get("href", "")
                    m = re.search(r"/kluby/(\d+)/([^/]+)/?", href)
                    if not m:
                        continue
                    cid = m.group(1)
                    name = a.get_text(" ", strip=True)
                    if not name or cid in seen_page:
                        continue
                    seen_page.add(cid)
                    page_clubs.append((cid, name, urljoin(BASE, href)))
                if not page_clubs:
                    break
                clubs_found.extend(page_clubs)
                # Check if next page exists
                next_link = soup.find("a", href=re.compile(rf"kluby\?page={page + 1}\b"))
                if not next_link:
                    break

            # Deduplicate
            unique_clubs = {cid: (name, url) for cid, name, url in clubs_found}
            detail_count = 0

            async def _fetch_club_detail(cid: str, name: str, url: str) -> None:
                nonlocal detail_count
                address = ""
                postcode = ""
                if fetch_details:
                    chtml = await client.get_text(url)
                    if chtml:
                        csoup = BeautifulSoup(chtml, "lxml")
                        maps_a = csoup.find("a", href=re.compile(r"google\.com/maps"))
                        if maps_a:
                            address = maps_a.get_text(" ", strip=True)
                            pm = re.search(r"\b\d{2}-\d{3}\b", address)
                            if pm:
                                postcode = pm.group(0)
                        detail_count += 1
                geo = extract_city_from_text(address or name)
                if not geo.norm_city and address:
                    geo = extract_city_from_text(name)
                self.repo.upsert_venue_club(
                    source="pzbil",
                    source_id=cid,
                    name=name,
                    norm_name=normalize_text(name),
                    city=geo.norm_city,
                    norm_city=geo.norm_city,
                    postcode=postcode,
                    address=address,
                    lat=geo.lat,
                    lng=geo.lng,
                    country_code="POL",
                )

            tasks = [_fetch_club_detail(cid, name, url) for cid, (name, url) in unique_clubs.items()]
            for i in range(0, len(tasks), 50):
                await asyncio.gather(*tasks[i : i + 50])
                self.repo.conn.commit()

        self._load_club_cache()
        self.repo.set_checkpoint("pzbil:clubs", str(len(unique_clubs)), {"details": detail_count})
        self.repo.conn.commit()
        return {"clubs": len(unique_clubs), "details": detail_count}

    async def sync_players_catalog(
        self,
        max_pages: int = 300,
        fetch_profiles: bool = True,
        only_missing_profiles: bool = True,
        profile_limit: int | None = None,
    ) -> dict[str, int]:
        """Harvest PZBil players catalog and individual player profiles (birth_year, license, achievements)."""
        self._load_club_cache()
        discovered: dict[str, dict[str, str]] = {}

        async with PoliteAsyncClient(SYNC_CONFIG.pzbil_max_concurrency, SYNC_CONFIG.pzbil_rps) as client:
            # Fetch page 1 first to discover total pages
            first_html = await client.get_text(f"{BASE}/zawodnicy", params={"page": 1})
            if not first_html:
                return {"catalog_players": 0, "profiles_fetched": 0}

            total_pages = self._extract_total_pages(first_html, default_max=max_pages)
            target_pages = min(total_pages, max_pages)
            self._parse_catalog_page(first_html, discovered)

            async def _fetch_page(p: int) -> None:
                html = await client.get_text(f"{BASE}/zawodnicy", params={"page": p})
                if html:
                    self._parse_catalog_page(html, discovered)

            # Fetch catalog pages concurrently in batches
            pages_to_fetch = list(range(2, target_pages + 1))
            for i in range(0, len(pages_to_fetch), 24):
                batch = pages_to_fetch[i : i + 24]
                await asyncio.gather(*[_fetch_page(p) for p in batch])

            # Upsert catalog basics immediately (skipping club/team entries like '- UKS 13 Joker -')
            new_or_updated_uids: list[str] = []
            for pid, info in discovered.items():
                if is_non_individual_name(info["name"]):
                    continue
                norm_city, lat, lng = self._resolve_club_geo(info.get("club_id", ""), info.get("club_name", ""))
                uid = self.repo.upsert_account(
                    source="pzbil",
                    source_id=pid,
                    full_name=info["name"],
                    url=info["url"],
                    badge="pzbil_official",
                    country_code="POL",
                    primary_club=info.get("club_name", ""),
                    primary_city=norm_city,
                    primary_lat=lat,
                    primary_lng=lng,
                    is_polish_scope=1,
                )
                new_or_updated_uids.append(uid)
            self.repo.conn.commit()

            profiles_fetched = 0
            if fetch_profiles:
                # Determine which profiles still need fetching
                existing_done: set[str] = set()
                if only_missing_profiles:
                    rows = self.repo.conn.execute(
                        "SELECT source_id FROM raw_sources WHERE source='pzbil' AND entity_type='player_profile'"
                    ).fetchall()
                    existing_done = {r["source_id"] for r in rows}

                to_fetch = [
                    (pid, info)
                    for pid, info in discovered.items()
                    if pid not in existing_done and not is_non_individual_name(info["name"])
                ]
                if profile_limit is not None:
                    to_fetch = to_fetch[:profile_limit]

                async def _fetch_profile(pid: str, info: dict[str, str]) -> None:
                    nonlocal profiles_fetched
                    phtml = await client.get_text(info["url"])
                    if not phtml:
                        return
                    parsed = self._parse_player_profile(pid, info["name"], info["url"], phtml)
                    self.repo.save_raw("pzbil", "player_profile", pid, parsed)

                    resolved_name = parsed.get("name") or info["name"]
                    if is_non_individual_name(resolved_name):
                        return

                    club_name = parsed.get("club_name") or info.get("club_name", "")
                    club_id = parsed.get("club_id") or info.get("club_id", "")
                    norm_city, lat, lng = self._resolve_club_geo(club_id, club_name)

                    uid = self.repo.upsert_account(
                        source="pzbil",
                        source_id=pid,
                        full_name=resolved_name,
                        url=info["url"],
                        badge="pzbil_official",
                        country_code="POL",
                        birth_year=parsed.get("birth_year"),
                        license_no=parsed.get("license_no", ""),
                        license_year=parsed.get("license_year"),
                        game_card_no=parsed.get("game_card_no", ""),
                        primary_club=club_name,
                        primary_city=norm_city,
                        primary_lat=lat,
                        primary_lng=lng,
                        is_polish_scope=1,
                    )

                    # Store historical achievements as synthetic tournament participations (great for clubs/years/categories!)
                    for idx_ach, ach in enumerate(parsed.get("achievements", [])):
                        t_name = ach.get("tournament", "")
                        season = ach.get("season")
                        if not t_name:
                            continue
                        ach_club = ach.get("club", "")
                        ach_cat_code = (ach.get("category", "") or "").upper()
                        cat = "open"
                        if ach_cat_code in ("K", "F"):
                            cat = "women"
                        elif ach_cat_code in ("J", "JM", "JK", "U18", "U17"):
                            cat = "junior"
                        elif ach_cat_code in ("S", "SEN"):
                            cat = "senior"
                        branch, disc = _infer_branch_from_text(ach.get("variant", "") + " " + t_name)
                        t_geo = extract_city_from_text(t_name)
                        c_geo_city, c_lat, c_lng = self._resolve_club_geo("", ach_club)
                        syn_tid = f"ach_{normalize_text(t_name)[:40]}_{season or 0}_{normalize_text(disc)}"
                        t_uid = self.repo.upsert_tournament(
                            source="pzbil",
                            source_id=syn_tid,
                            name=t_name,
                            norm_name=normalize_text(t_name),
                            event_type="achievement",
                            start_date=f"{season}-01-01" if season else "",
                            year=season,
                            discipline=disc,
                            branch=branch,
                            category=cat,
                            city=t_geo.norm_city,
                            norm_city=t_geo.norm_city,
                            lat=t_geo.lat,
                            lng=t_geo.lng,
                        )
                        self.repo.upsert_participation(
                            account_uid=uid,
                            tournament_uid=t_uid,
                            source="pzbil",
                            event_date=f"{season}-01-01" if season else "",
                            club_name=ach_club,
                            city=c_geo_city or t_geo.norm_city,
                            norm_city=c_geo_city or t_geo.norm_city,
                            lat=c_lat or t_geo.lat,
                            lng=c_lng or t_geo.lng,
                            category=cat,
                            branch=branch,
                        )
                    profiles_fetched += 1
                    if self.on_account_callback:
                        self.on_account_callback(uid)

                for i in range(0, len(to_fetch), 40):
                    batch = to_fetch[i : i + 40]
                    await asyncio.gather(*[_fetch_profile(pid, info) for pid, info in batch])
                    self.repo.conn.commit()

        self.repo.set_checkpoint(
            "pzbil:players",
            str(len(discovered)),
            {"pages": target_pages, "profiles_fetched": profiles_fetched},
        )
        self.repo.conn.commit()
        return {"catalog_players": len(discovered), "profiles_fetched": profiles_fetched}

    async def sync_rankings(self) -> dict[str, int]:
        """Fetch current PZBil rankings to enrich gender/age category hints and active clubs."""
        self._load_club_cache()
        updated = 0
        async with PoliteAsyncClient(SYNC_CONFIG.pzbil_max_concurrency, SYNC_CONFIG.pzbil_rps) as client:
            for slug, category, gender_hint, branch in RANKING_SLUGS:
                url = f"{BASE}/ranking/{slug}"
                html = await client.get_text(url)
                if not html:
                    continue
                soup = BeautifulSoup(html, "lxml")
                t_uid = self.repo.upsert_tournament(
                    source="pzbil",
                    source_id=f"ranking_{slug}",
                    name=f"PZBil Ranking {slug}",
                    norm_name=normalize_text(f"pzbil ranking {slug}"),
                    event_type="ranking",
                    year=2026,
                    branch=branch,
                    category=category,
                    url=url,
                )
                for row in soup.select("table tr"):
                    p_link = row.find("a", href=re.compile(r"/zawodnicy/\d+/"))
                    if not p_link:
                        continue
                    m = re.search(r"/zawodnicy/(\d+)/", p_link.get("href", ""))
                    if not m:
                        continue
                    pid = m.group(1)
                    pname = p_link.get_text(" ", strip=True)
                    if is_non_individual_name(pname):
                        continue
                    c_link = row.find("a", href=re.compile(r"/kluby/\d+/"))
                    club_name = c_link.get_text(" ", strip=True) if c_link else ""
                    club_id = ""
                    if c_link:
                        cm = re.search(r"/kluby/(\d+)/", c_link.get("href", ""))
                        if cm:
                            club_id = cm.group(1)
                    norm_city, lat, lng = self._resolve_club_geo(club_id, club_name)
                    uid = self.repo.upsert_account(
                        source="pzbil",
                        source_id=pid,
                        full_name=pname,
                        url=urljoin(BASE, p_link.get("href", "")),
                        badge="pzbil_official",
                        country_code="POL",
                        gender_hint=gender_hint,
                        age_category_hint=category if category in ("junior", "senior") else "",
                        primary_club=club_name,
                        primary_city=norm_city,
                        primary_lat=lat,
                        primary_lng=lng,
                    )
                    self.repo.upsert_participation(
                        account_uid=uid,
                        tournament_uid=t_uid,
                        source="pzbil",
                        event_date="2026-01-01",
                        club_name=club_name,
                        city=norm_city,
                        norm_city=norm_city,
                        lat=lat,
                        lng=lng,
                        category=category,
                        branch=branch,
                    )
                    updated += 1
                self.repo.conn.commit()
        return {"ranking_entries": updated}

    async def sync_tournaments(self, max_pages: int = 10, max_tournaments: int = 120) -> dict[str, int]:
        """Harvest PZBil tournaments index & starting lists (/tournament/players?id=...)."""
        self._load_club_cache()
        tournaments_meta: dict[str, dict[str, Any]] = {}

        async with PoliteAsyncClient(SYNC_CONFIG.pzbil_max_concurrency, SYNC_CONFIG.pzbil_rps) as client:
            for page in range(1, max_pages + 1):
                html = await client.get_text(f"{BASE}/tournament/index", params={"page": page})
                if not html:
                    break
                soup = BeautifulSoup(html, "lxml")
                found_on_page = 0
                for tr in soup.select("table tr"):
                    links = tr.find_all("a", href=re.compile(r"/tournament/(?:view|players)\?id=\d+"))
                    if not links:
                        continue
                    tid_m = re.search(r"id=(\d+)", links[0].get("href", ""))
                    if not tid_m:
                        continue
                    tid = tid_m.group(1)
                    row_text = tr.get_text(" ", strip=True)
                    date_m = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", row_text)
                    start_date = date_m.group(1) if date_m else ""
                    # Pick best title text from td cells
                    tds = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
                    title = max((t for t in tds if not re.match(r"^\d{4}-\d{2}-\d{2}$", t)), key=len, default=row_text[:120])
                    has_players = any("players" in (a.get("href", "")) for a in links)
                    tournaments_meta[tid] = {
                        "id": tid,
                        "name": title,
                        "start_date": start_date,
                        "has_players": has_players,
                    }
                    found_on_page += 1
                if found_on_page == 0 or len(tournaments_meta) >= max_tournaments:
                    break

            fetched_lists = 0
            participations_added = 0
            items = list(tournaments_meta.values())[:max_tournaments]

            async def _fetch_tourn_players(meta: dict[str, Any]) -> None:
                nonlocal fetched_lists, participations_added
                tid = meta["id"]
                title = meta["name"]
                start_date = meta["start_date"]
                year = int(start_date[:4]) if len(start_date) >= 4 and start_date[:4].isdigit() else None
                cat, gender = _infer_category_from_title(title)
                branch, disc = _infer_branch_from_text(title)
                geo = extract_city_from_text(title)

                t_uid = self.repo.upsert_tournament(
                    source="pzbil",
                    source_id=tid,
                    name=title,
                    norm_name=normalize_text(title),
                    event_type="tournament",
                    start_date=start_date,
                    year=year,
                    discipline=disc,
                    branch=branch,
                    category=cat,
                    city=geo.norm_city,
                    norm_city=geo.norm_city,
                    lat=geo.lat,
                    lng=geo.lng,
                    url=f"{BASE}/tournament/players?id={tid}",
                )

                # Fetch starting list if not already fetched
                row_check = self.repo.conn.execute(
                    "SELECT participants_fetched FROM tournaments WHERE tournament_uid=?", (t_uid,)
                ).fetchone()
                if row_check and row_check["participants_fetched"]:
                    return

                phtml = await client.get_text(f"{BASE}/tournament/players", params={"id": tid})
                if not phtml:
                    return
                psoup = BeautifulSoup(phtml, "lxml")
                # Check if title/date is clearer inside the page
                h_tag = psoup.find(["h1", "h2", "h3"])
                if h_tag:
                    ht = h_tag.get_text(" ", strip=True)
                    if len(ht) > 5:
                        title = ht
                for tr in psoup.select("table tr"):
                    p_a = tr.find("a", href=re.compile(r"/zawodnicy/\d+/"))
                    if not p_a:
                        continue
                    pm = re.search(r"/zawodnicy/(\d+)/", p_a.get("href", ""))
                    if not pm:
                        continue
                    pid = pm.group(1)
                    pname = p_a.get_text(" ", strip=True)
                    if is_non_individual_name(pname):
                        continue
                    tds = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
                    club_name = tds[2] if len(tds) > 2 else ""
                    lic = tds[3] if len(tds) > 3 and "/" in tds[3] else ""
                    lic_year = int(lic.split("/")[1]) if "/" in lic and lic.split("/")[1].isdigit() else None
                    card = tds[4] if len(tds) > 4 and tds[4].isdigit() else ""
                    c_city, c_lat, c_lng = self._resolve_club_geo("", club_name)

                    uid = self.repo.upsert_account(
                        source="pzbil",
                        source_id=pid,
                        full_name=pname,
                        url=urljoin(BASE, p_a.get("href", "")),
                        badge="pzbil_official",
                        country_code="POL",
                        license_no=lic,
                        license_year=lic_year,
                        game_card_no=card,
                        gender_hint=gender,
                        age_category_hint=cat if cat in ("junior", "senior") else "",
                        primary_club=club_name,
                        primary_city=c_city,
                        primary_lat=c_lat,
                        primary_lng=c_lng,
                    )
                    self.repo.upsert_participation(
                        account_uid=uid,
                        tournament_uid=t_uid,
                        source="pzbil",
                        event_date=start_date,
                        club_name=club_name,
                        city=geo.norm_city or c_city,
                        norm_city=geo.norm_city or c_city,
                        lat=geo.lat or c_lat,
                        lng=geo.lng or c_lng,
                        category=cat,
                        branch=branch,
                    )
                    participations_added += 1

                self.repo.conn.execute(
                    "UPDATE tournaments SET participants_fetched=1 WHERE tournament_uid=?", (t_uid,)
                )
                fetched_lists += 1

            for i in range(0, len(items), 20):
                await asyncio.gather(*[_fetch_tourn_players(m) for m in items[i : i + 20]])
                self.repo.conn.commit()

        return {"tournaments_indexed": len(items), "starting_lists_fetched": fetched_lists, "participations": participations_added}

    # ------------------------------------------------------------------
    # Internal HTML parsers
    # ------------------------------------------------------------------
    def _extract_total_pages(self, html: str, default_max: int) -> int:
        # Look for "zawodnicy: 1-24 z 5435"
        m = re.search(r"1-24\s+z\s+(\d+)", html)
        if m:
            total = int(m.group(1))
            return (total + 23) // 24
        # Fallback: max page number in pagination links
        pages = [int(x) for x in re.findall(r"zawodnicy\?page=(\d+)", html)]
        return max(pages) if pages else default_max

    def _parse_catalog_page(self, html: str, out: dict[str, dict[str, str]]) -> None:
        soup = BeautifulSoup(html, "lxml")
        for h6 in soup.find_all("h6"):
            a = h6.find("a", href=re.compile(r"/zawodnicy/\d+/"))
            if not a:
                continue
            href = a.get("href", "")
            m = re.search(r"/zawodnicy/(\d+)/", href)
            if not m:
                continue
            pid = m.group(1)
            name = a.get_text(" ", strip=True)
            # Find associated club link inside parent container
            club_name = ""
            club_id = ""
            parent = h6.parent
            if parent:
                ca = parent.find("a", href=re.compile(r"/kluby/\d+/"))
                if ca:
                    club_name = ca.get_text(" ", strip=True)
                    cm = re.search(r"/kluby/(\d+)/", ca.get("href", ""))
                    if cm:
                        club_id = cm.group(1)
            out[pid] = {
                "id": pid,
                "name": name,
                "url": urljoin(BASE, href),
                "club_name": club_name,
                "club_id": club_id,
            }

    def _parse_player_profile(self, pid: str, fallback_name: str, url: str, html: str) -> dict[str, Any]:
        soup = BeautifulSoup(html, "lxml")
        section = soup.find("section") or soup
        text = section.get_text("\n", strip=True)

        name = fallback_name
        h = section.find(["h1", "h2", "h3", "h4"])
        if h:
            ht = h.get_text(" ", strip=True)
            if ht and "zawodnicy" not in ht.lower():
                name = ht

        club_name = ""
        club_id = ""
        ca = section.find("a", href=re.compile(r"/kluby/\d+/"))
        if ca:
            club_name = ca.get_text(" ", strip=True)
            cm = re.search(r"/kluby/(\d+)/", ca.get("href", ""))
            if cm:
                club_id = cm.group(1)

        birth_year: int | None = None
        bm = re.search(r"Rok urodzenia:\s*(\d{4})", text)
        if bm:
            by = int(bm.group(1))
            if 1920 <= by <= 2022:
                birth_year = by

        license_no = ""
        license_year: int | None = None
        lm = re.search(r"Nr licencji:\s*([0-9A-Za-z/\-]+)", text)
        if lm:
            license_no = lm.group(1).strip()
            if "/" in license_no:
                yr_part = license_no.split("/")[-1]
                if yr_part.isdigit() and len(yr_part) == 4:
                    license_year = int(yr_part)

        game_card_no = ""
        gm = re.search(r"Nr karty prawa do gry:\s*([0-9A-Za-z/\-]+)", text)
        if gm:
            game_card_no = gm.group(1).strip()

        achievements: list[dict[str, Any]] = []
        table = section.find("table")
        if table:
            for tr in table.select("tbody tr, tr"):
                tds = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
                if len(tds) >= 6:
                    achievements.append(
                        {
                            "club": tds[1],
                            "tournament": tds[2],
                            "category": tds[3],
                            "variant": tds[4],
                            "season": _parse_int(tds[5]),
                        }
                    )

        return {
            "id": pid,
            "name": name,
            "url": url,
            "club_name": club_name,
            "club_id": club_id,
            "birth_year": birth_year,
            "license_no": license_no,
            "license_year": license_year,
            "game_card_no": game_card_no,
            "achievements": achievements,
        }
