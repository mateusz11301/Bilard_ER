# Uruchamia panel webowy Bilard Entity Resolution jako niezależny proces w tle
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
$proc = Start-Process -FilePath $CLI `
    -ArgumentList "serve", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $BackendDir `
    -WindowStyle Hidden `
    -PassThru

Write-Host "Panel webowy uruchomiony w tle (PID=$($proc.Id)) pod adresem: http://127.0.0.1:8000" -ForegroundColor Green
