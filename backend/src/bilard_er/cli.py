from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from bilard_er.config import DEFAULT_DB_PATH, DEFAULT_EXPORT_DIR
from bilard_er.connectors.cuescore import CueScoreConnector
from bilard_er.connectors.pzbil import PZBilConnector
from bilard_er.db.repository import Repository
from bilard_er.db.schema import get_connection, init_db
from bilard_er.er.engine import EntityResolutionEngine
from bilard_er.er.scorer import train_active_learning_model, train_splink_em_weights
from bilard_er.features.builder import rebuild_account_features

app = typer.Typer(help="Bilard Entity Resolution: CueScore + PZBil -> Jedna Baza Polskich Graczy")
console = Console()


@app.command()
def init(db: Path = typer.Option(DEFAULT_DB_PATH, help="Ścieżka do pliku SQLite")) -> None:
    """Inicjalizuje bazę danych SQLite (Bronze / Silver / Gold)."""
    path = init_db(db)
    console.print(f"[green]Zainicjalizowano bazę danych:[/green] {path}")


@app.command("sync-pzbil")
def sync_pzbil(
    db: Path = typer.Option(DEFAULT_DB_PATH, help="Ścieżka do SQLite"),
    clubs: bool = typer.Option(True, help="Pobierz kluby z adresami"),
    players: bool = typer.Option(True, help="Pobierz katalog zawodników"),
    profiles: bool = typer.Option(True, help="Pobierz pełne profile (rocznik, licencja, sukcesy)"),
    profile_limit: Optional[int] = typer.Option(None, help="Opcjonalny limit profili do pobrania"),
    max_player_pages: int = typer.Option(300, help="Maks. liczba stron katalogu zawodników"),
    rankings: bool = typer.Option(True, help="Pobierz aktualne rankingi PZBil"),
    tournaments: bool = typer.Option(True, help="Pobierz listy startowe turniejów PZBil"),
    max_tournament_pages: int = typer.Option(8, help="Maks. stron archiwum turniejów"),
    max_tournaments: int = typer.Option(120, help="Maks. liczba turniejów do pobrania"),
    live_resolve: bool = typer.Option(False, help="Rozwiązuj encje na bieżąco podczas pobierania"),
) -> None:
    """Pobiera dane z pzbil.pl (kluby, zawodnicy, profile, rankingi, turnieje)."""
    init_db(db)
    conn = get_connection(db)
    repo = Repository(conn)
    engine = EntityResolutionEngine(conn) if live_resolve else None
    cb = (lambda uid: engine.resolve_account_live(uid)) if engine else None
    connector = PZBilConnector(repo, on_account_callback=cb)

    async def _run() -> None:
        if clubs:
            console.print("[cyan]Pobieram kluby PZBil (z adresami i miastami)...[/cyan]")
            res = await connector.sync_clubs()
            console.print("  Kluby:", res)
        if rankings:
            console.print("[cyan]Pobieram rankingi PZBil (Open/Kobiety/Juniorzy/Seniorzy/Heyball)...[/cyan]")
            res = await connector.sync_rankings()
            console.print("  Rankingi:", res)
        if tournaments:
            console.print("[cyan]Pobieram turnieje i listy startowe PZBil...[/cyan]")
            res = await connector.sync_tournaments(max_pages=max_tournament_pages, max_tournaments=max_tournaments)
            console.print("  Turnieje:", res)
        if players:
            console.print("[cyan]Pobieram katalog i profile zawodników PZBil...[/cyan]")
            res = await connector.sync_players_catalog(
                max_pages=max_player_pages,
                fetch_profiles=profiles,
                only_missing_profiles=True,
                profile_limit=profile_limit,
            )
            console.print("  Zawodnicy:", res)

    try:
        asyncio.run(_run())
        console.print("[green]Synchronizacja PZBil zakończona![/green]")
    finally:
        conn.close()


@app.command("sync-cuescore")
def sync_cuescore(
    db: Path = typer.Option(DEFAULT_DB_PATH, help="Ścieżka do SQLite"),
    from_date: str = typer.Option("2025-01-01", help="Data początkowa YYYY-MM-DD (od 2016-01-01 dla pełnej historii)"),
    to_date: str = typer.Option("2026-12-31", help="Data końcowa YYYY-MM-DD"),
    max_events: Optional[int] = typer.Option(None, help="Opcjonalny limit odkrywanych turniejów"),
    detail_limit: int = typer.Option(500, help="Liczba turniejów do pobrania w pełni (uczestnicy + mecze + klub)"),
    fetch_matches: bool = typer.Option(True, help="Pobierz również pełne mecze (graf rywali + Elo)"),
    pzbil_lookup: int = typer.Option(0, help="Dodatkowe wyszukanie N niedopasowanych graczy PZBil w wyszukiwarce CueScore"),
    live_resolve: bool = typer.Option(False, help="Rozwiązuj encje na bieżąco podczas pobierania"),
) -> None:
    """Pobiera polskie turnieje, ligi, uczestników i mecze z API CueScore."""
    init_db(db)
    conn = get_connection(db)
    repo = Repository(conn)
    engine = EntityResolutionEngine(conn) if live_resolve else None
    cb = (lambda uid: engine.resolve_account_live(uid)) if engine else None
    connector = CueScoreConnector(repo, on_account_callback=cb)

    async def _run() -> None:
        console.print(f"[cyan]Odkrywam polskie turnieje i ligi CueScore ({from_date} .. {to_date})...[/cyan]")
        d_res = await connector.discover_polish_events(from_date, to_date, max_events=max_events)
        console.print("  Odkryte wydarzenia:", d_res)

        if detail_limit > 0:
            console.print(f"[cyan]Pobieram szczegóły, uczestników i mecze (limit={detail_limit})...[/cyan]")
            f_res = await connector.fetch_pending_tournament_details(limit=detail_limit, fetch_matches=fetch_matches)
            console.print("  Szczegóły turniejów:", f_res)

        if pzbil_lookup > 0:
            console.print(f"[cyan]Szukam w CueScore niedopasowanych zawodników z PZBil (limit={pzbil_lookup})...[/cyan]")
            l_res = await connector.lookup_unmatched_pzbil_players(limit=pzbil_lookup)
            console.print("  Lookup PZBil->CueScore:", l_res)

    try:
        asyncio.run(_run())
        console.print("[green]Synchronizacja CueScore zakończona![/green]")
    finally:
        conn.close()


@app.command("sync-live")
def sync_live(
    db: Path = typer.Option(DEFAULT_DB_PATH, help="Ścieżka do SQLite"),
    days_back: int = typer.Option(14, help="Ile dni wstecz odświeżyć turnieje CueScore"),
) -> None:
    """Bieżąca synchronizacja przyrostowa (nowe turnieje CueScore + rankingi/turnieje PZBil) z natychmiastowym Entity Resolution."""
    init_db(db)
    conn = get_connection(db)
    repo = Repository(conn)
    engine = EntityResolutionEngine(conn)
    touched: set[str] = set()

    cs = CueScoreConnector(repo, on_account_callback=touched.add)
    pz = PZBilConnector(repo, on_account_callback=touched.add)

    async def _run() -> None:
        console.print(f"[cyan]Live sync CueScore (ostatnie {days_back} dni)...[/cyan]")
        cs_res = await cs.sync_recent_live(days_back=days_back)
        console.print("  CueScore:", cs_res)

        console.print("[cyan]Live sync PZBil (rankingi + najnowsze turnieje)...[/cyan]")
        r_res = await pz.sync_rankings()
        t_res = await pz.sync_tournaments(max_pages=2, max_tournaments=25)
        console.print("  PZBil:", {**r_res, **t_res})

    try:
        asyncio.run(_run())
        console.print(f"[cyan]Aktualizuję cechy i rozwiązuję {len(touched)} kont na bieżąco...[/cyan]")
        rebuild_account_features(conn, only_dirty=True)
        merged_live = 0
        queued_live = 0
        for uid in touched:
            r = engine.resolve_account_live(uid)
            if r.get("action") == "merged":
                merged_live += 1
            queued_live += int(r.get("review_queued", 0))
        console.print(f"[green]Live sync zakończony![/green] Konta zaktualizowane={len(touched)}, nowe scalenia={merged_live}, do weryfikacji={queued_live}")
    finally:
        conn.close()


@app.command("train-ml")
def train_ml(db: Path = typer.Option(DEFAULT_DB_PATH, help="Ścieżka do SQLite")) -> None:
    """Kalibruje wagi Fellegi-Sunter przez Splink EM oraz doucza model Active Learning."""
    conn = get_connection(db)
    try:
        console.print("[cyan]Kalibracja wag Fellegi-Sunter przez Splink (DuckDB EM)...[/cyan]")
        em_res = train_splink_em_weights(conn)
        console.print("  Splink EM:", em_res)

        console.print("[cyan]Trening modelu Active Learning na etykietach z kolejki weryfikacji...[/cyan]")
        al_res = train_active_learning_model(conn)
        console.print("  Active Learning:", al_res)
    finally:
        conn.close()


@app.command()
def resolve(
    db: Path = typer.Option(DEFAULT_DB_PATH, help="Ścieżka do SQLite"),
    calibrate_splink: bool = typer.Option(True, help="Najpierw skalibruj wagi przez Splink EM"),
) -> None:
    """Uruchamia pełny potok Entity Resolution: cechy -> turnieje -> CANNOT_LINK -> scoring -> klastrowanie -> Złote Profile."""
    conn = get_connection(db)
    try:
        if calibrate_splink:
            console.print("[cyan]Buduję cechy Silver i kalibruję Splink EM...[/cyan]")
            rebuild_account_features(conn, only_dirty=False)
            em_res = train_splink_em_weights(conn)
            console.print("  Splink EM:", em_res)
            al_res = train_active_learning_model(conn)
            console.print("  Active Learning:", al_res)

        console.print("[cyan]Uruchamiam silnik Entity Resolution (Batch + Constrained Clustering)...[/cyan]")
        engine = EntityResolutionEngine(conn)
        res = engine.resolve_all_batch(rebuild_features=not calibrate_splink)
        console.print("[green]Entity Resolution zakończone![/green]")
        console.print_json(data=res)
    finally:
        conn.close()


@app.command()
def stats(db: Path = typer.Option(DEFAULT_DB_PATH, help="Ścieżka do SQLite")) -> None:
    """Wyświetla podsumowanie stanu zintegrowanej bazy graczy."""
    conn = get_connection(db)
    try:
        st = Repository(conn).get_stats()
        tbl = Table(title="Bilard Entity Resolution – Statystyki bazy")
        tbl.add_column("Metryka", style="cyan")
        tbl.add_column("Wartość", style="bold green", justify="right")
        for k, v in st.items():
            tbl.add_row(k, str(v))
        console.print(tbl)
    finally:
        conn.close()


@app.command("export")
def export_data(
    db: Path = typer.Option(DEFAULT_DB_PATH, help="Ścieżka do SQLite"),
    out_dir: Path = typer.Option(DEFAULT_EXPORT_DIR, help="Katalog eksportu"),
) -> None:
    """Eksportuje Golden Players oraz tabelę Crosswalk do JSON i CSV."""
    out_dir.mkdir(parents=True, exist_ok=True)
    conn = get_connection(db)
    try:
        golden = [dict(r) for r in conn.execute("SELECT * FROM golden_players ORDER BY tournaments_total DESC").fetchall()]
        links = [
            dict(r)
            for r in conn.execute(
                """
                SELECT il.golden_id, il.account_uid, sa.source, sa.source_id, sa.full_name,
                       sa.badge, sa.birth_year, sa.license_no, sa.primary_city, sa.primary_club,
                       sa.url, il.match_confidence, il.link_method
                FROM identity_links il
                JOIN source_accounts sa ON il.account_uid = sa.account_uid
                ORDER BY il.golden_id, sa.source
                """
            ).fetchall()
        ]
        (out_dir / "golden_players.json").write_text(json.dumps(golden, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "identity_crosswalk.json").write_text(json.dumps(links, ensure_ascii=False, indent=2), encoding="utf-8")

        if golden:
            with (out_dir / "golden_players.csv").open("w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=list(golden[0].keys()))
                w.writeheader()
                w.writerows(golden)
        if links:
            with (out_dir / "identity_crosswalk.csv").open("w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=list(links[0].keys()))
                w.writeheader()
                w.writerows(links)

        console.print(f"[green]Wyeksportowano {len(golden)} Złotych Graczy i {len(links)} powiązań do {out_dir}[/green]")
    finally:
        conn.close()


@app.command()
def serve(
    db: Path = typer.Option(DEFAULT_DB_PATH, help="Ścieżka do SQLite"),
    host: str = typer.Option("127.0.0.1", help="Host serwera"),
    port: int = typer.Option(8000, help="Port serwera"),
) -> None:
    """Uruchamia panel webowy (Human-in-the-Loop Review Queue + Golden Player Explorer + Live Sync)."""
    import os
    import uvicorn

    os.environ["BILARD_DB_PATH"] = str(db)
    init_db(db)
    console.print(f"[green]Panel webowy dostępny pod adresem:[/green] http://{host}:{port}")
    uvicorn.run("bilard_er.web.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
