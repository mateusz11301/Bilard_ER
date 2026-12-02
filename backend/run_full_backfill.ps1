# Pełny, wznawialny backfill historyczny (PZBil + CueScore 2016-2026)
$ErrorActionPreference = "Stop"

$BackendDir = $PSScriptRoot
$RepoRoot = Split-Path -Parent $BackendDir
$TmpDir = Join-Path $RepoRoot ".tmp"
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null
$env:TEMP = $TmpDir
$env:TMP  = $TmpDir
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"

$CLI = Join-Path $BackendDir ".venv\Scripts\bilard-er.exe"

Write-Host "=== 1/4: Pobieranie pełnej historii PZBil (kluby, zawodnicy + profile, rankingi, turnieje) ===" -ForegroundColor Cyan
& $CLI sync-pzbil --max-tournaments 900

Write-Host "=== 2/4: Odkrywanie i pobieranie polskich turniejów CueScore (2016-2026) w partiach ===" -ForegroundColor Cyan
# Można przerywać i wznawiać w dowolnym momencie (tournaments.participants_fetched=0)
& $CLI sync-cuescore --from-date 2016-01-01 --to-date 2026-12-31 --detail-limit 20000 --pzbil-lookup 1500

Write-Host "=== 3/4: Kalibracja Splink EM + Active Learning + Entity Resolution ===" -ForegroundColor Cyan
& $CLI resolve --calibrate-splink

Write-Host "=== 4/4: Eksport Golden Players & Crosswalk ===" -ForegroundColor Cyan
& $CLI export
& $CLI stats
