# Bilard Entity Resolution (PZBil + CueScore)

System klasy **Entity Resolution (ML + Big Data)** łączący dane polskich graczy bilardowych z dwóch niezależnych źródeł — **PZBil** (`pzbil.pl`) oraz **CueScore** (`cuescore.com`) — w jedną spójną bazę **SQLite** (*Golden Record + Crosswalk*), działający zarówno w trybie historycznego backfillu, jak i **na bieżąco (Live Streaming)** podczas pobierania nowych rekordów z API.

---

## Rozwiązywane problemy (bez PESEL-u, e-maila i telefonu)

1. **Homonimy** – różne osoby o tym samym imieniu i nazwisku (np. kilku graczy o tym samym nazwisku w różnych miastach lub w tym samym turnieju). System egzekwuje **asymetrię ryzyka**: połączenie dwóch różnych osób (*False Positive*) jest znacznie groźniejsze niż pozostawienie duplikatu (*False Negative*).
2. **Przypadkowe duplikaty kont** – np. konto zweryfikowane (`claimed`) i tymczasowe (`unverified`) utworzone przez organizatora na CueScore, lub powielone profile w PZBil.
3. **Literówki, pseudonimy i transliteracja z cyrylicy** – różnice w pisowni UA/BY/RU ↔ PL/EN (`Dzymitry Hryb` ↔ `Dzmitry Hryb` ↔ `Дмитрий Гриб`, `Mariia Isaienko` ↔ `Maria Isaienko`), polskie znaki diakrytyczne, pseudonimy (`Tomek "Wendka" Wendicki`), zamieniona kolejność (`Nazwisko Imię`).

---

## Architektura i kluczowe mechanizmy

* **Model danych Bronze → Silver → Gold w SQLite** (`data/bilard.db`, tryb WAL):
  * **Bronze**: `raw_sources`, `sync_checkpoints` (wznawialne pobieranie).
  * **Silver**: `source_accounts`, `blocking_index`, `venues_clubs`, `tournaments`, `tournament_links`, `participations`, `matches`, `name_frequencies`.
  * **Gold & Governance**: `golden_players` (Złoty Rekord), `identity_links` (Crosswalk do wszystkich ID źródłowych), `pairwise_constraints` (`CANNOT_LINK` / `MUST_LINK`), `review_queue`, `ml_training_labels`, `merge_audit_log`.
* **Normalizacja slawistyczna i wieloprzebiegowe blokowanie (`blocking_index`)**:
  * Transliteracja cyrylicy, składanie polskich znaków, kanonizacja fonetyczna (`slavic_canonical`), słownik wariantów imion (`FIRST_NAME_GROUP_MAP`) oraz 7 indeksów blokujących redukujących liczbę porównań o **>99,7%** i umożliwiających wyszukiwanie kandydatów w czasie $O(1)$ w trybie Live.
* **Twarde reguły wykluczeń (`CANNOT-LINK`)**:
  * Ten sam turniej w tym samym źródle, bezpośredni mecz przeciwko sobie, konflikt czasowo-przestrzenny (>140 km tego samego dnia na współrzędnych turniejów), różny rocznik urodzenia, różny numer licencji PZBil oraz konflikt kategorii wiekowej (Junior vs Senior).
* **Hybrydowe uczenie maszynowe i tarcze anty-pomyłkowe**:
  * Probabilistyczny model **Fellegi-Suntera** z wagami rzadkości nazwisk (TF) kalibrowany algorytmem EM przez **Splink 5.0 (DuckDB)**.
  * **Active Learning** (`scikit-learn` `LogisticRegression`) douczany na decyzjach moderatora z panelu webowego.
  * Cechy kontekstowe: most turniejowy PZBil↔CueScore, rozkład miast i odległość Haversine (z wyjątkiem podróżnym dla ogólnopolskich mistrzostw), kluby/lokale, graf wspólnych przeciwników, odmiana gry i szacowane Elo.
  * **3 strefy decyzji** (`Auto-Merge` / `Review Queue` / `Separate`) + tarcze chroniące przed scalaniem odrębnych nazwisk, rodzeństwa i popularnych homonimów bez kontekstu.
* **Constrained Graph Clustering**:
  * Klastrowanie z twardą weryfikacją `CANNOT-LINK` — zapobiega przechodniemu sklejeniu różnych osób (`A ~ B`, `B ~ C`, ale `CANNOT-LINK(A, C)`).

---

## Struktura repozytorium

```text
.
├── backend/
│   ├── src/bilard_er/
│   │   ├── connectors/      # Asynchroniczne konektory PZBil i CueScore (rate-limit + retry + checkpointy)
│   │   ├── db/              # Schemat SQLite (Bronze/Silver/Gold) i repozytorium zapytań
│   │   ├── normalization/   # Cyrylica, diakrytyki, kanonizacja slawistyczna, geokoder polskich miast
│   │   ├── features/        # Most turniejowy PZBil↔CueScore i budowa cech (Silver Feature Store)
│   │   ├── er/              # Reguły CANNOT-LINK, Splink EM + Active Learning, Clustering, Survivorship, Live Engine
│   │   ├── web/             # Panel webowy FastAPI + SPA (weryfikacja, wyszukiwarka gotowych i szarej strefy)
│   │   ├── cli.py           # Interfejs wiersza poleceń (bilard-er)
│   │   └── config.py        # Konfiguracja ścieżek, progów i limitów API
│   ├── tests/               # Testy jednostkowe i regresyjne (pytest)
│   ├── pyproject.toml
│   ├── requirements.txt
│   ├── start_web.ps1        # Uruchomienie panelu webowego w tle (Windows PowerShell)
│   └── run_full_backfill.ps1 # Wznawialny pełny backfill 2016–2026 (Windows PowerShell)
├── notebooks/
│   └── bilard_entity_resolution_lab.ipynb  # Interaktywne laboratorium krok po kroku z opisem i wynikami
└── data/                    # Katalog lokalny (generowany automatycznie: bilard.db, models/, exports/)
```

---

## Instalacja

Wymagany **Python 3.12+**. Z katalogu głównego repozytorium:

```powershell
# Windows (PowerShell)
cd backend
python -m venv .venv
.\.venv\Scripts\activate
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\pip.exe install --no-deps --no-build-isolation -e .
```

```bash
# Linux / macOS
cd backend
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps --no-build-isolation -e .
```

---

## Szybki start (CLI i Panel Webowy)

### 1. Inicjalizacja bazy i pobranie danych

```powershell
# Z katalogu backend/
.\.venv\Scripts\bilard-er.exe init

# Pilotaż / bieżące dane (PZBil + wybrane okno CueScore)
.\.venv\Scripts\bilard-er.exe sync-pzbil --max-tournaments 60
.\.venv\Scripts\bilard-er.exe sync-cuescore --from-date 2026-08-01 --to-date 2026-12-31 --detail-limit 200 --pzbil-lookup 150

# Kalibracja Splink EM + Entity Resolution + eksport CSV/JSON
.\.venv\Scripts\bilard-er.exe resolve --calibrate-splink
.\.venv\Scripts\bilard-er.exe export
.\.venv\Scripts\bilard-er.exe stats
```

### 2. Panel Webowy (Human-in-the-Loop + wyszukiwarka)

```powershell
# Uruchomienie interaktywne:
.\.venv\Scripts\bilard-er.exe serve --host 127.0.0.1 --port 8000

# Lub jako niezależny proces w tle (Windows):
powershell -ExecutionPolicy Bypass -File backend/start_web.ps1
```

Panel dostępny jest pod adresem `http://127.0.0.1:8000` i oferuje:
* **Szybką wspólną wyszukiwarkę** przeszukującą jednocześnie **gotowych Złotych Graczy** i **kolejkę do przejrzenia** (bez wrażliwości na polskie znaki, po aliasach/pseudonimach, mieście, klubie, licencji i ID).
* **Kolejkę weryfikacji (szara strefa)** z przejrzystym rozbiciem wag cech i 1-klikowymi decyzjami (`Scal` / `Rozdziel` / `Pomiń`) zasilającymi **Active Learning**.
* **Przeglądarkę Złotej Bazy Graczy (Crosswalk)** z możliwością ręcznego rozdzielenia błędnie scalonego konta.
* Przyciski **Live Sync (14 dni)** oraz **Doucz ML + Przelicz**.

### 3. Synchronizacja na bieżąco (Live Streaming)

```powershell
.\.venv\Scripts\bilard-er.exe sync-live --days-back 14
```

Polecenie nadaje się do cyklicznego harmonogramu (np. Windows Task Scheduler / `cron`): pobiera bieżące turnieje i w locie dopina lub kieruje do weryfikacji nowo napływające konta.

### 4. Pełny wznawialny backfill historyczny (2016–2026)

```powershell
powershell -ExecutionPolicy Bypass -File backend/run_full_backfill.ps1
```

Proces zapisuje checkpointy w SQLite i można go w każdej chwili bezpiecznie przerwać oraz wznowić.

---

## Laboratorium ML (Jupyter Notebook)

Pełne przejście przez cały algorytm, eksperymenty i wyjaśnienia matematyczne znajduje się w notatniku:
* [`notebooks/bilard_entity_resolution_lab.ipynb`](notebooks/bilard_entity_resolution_lab.ipynb)

Notatnik otwiera bazę `data/bilard.db` wyłącznie w trybie **read-only** (a symulacje Active Learning i Live Streaming wykonuje w pamięci RAM).

---

## Testy

```powershell
cd backend
.\.venv\Scripts\pytest.exe -v
```
