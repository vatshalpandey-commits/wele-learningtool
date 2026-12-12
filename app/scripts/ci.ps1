# WeLe quality gate (ADR-0027): everything that needs no GPU, no real models and no real media.
# Run from anywhere:   powershell -ExecutionPolicy Bypass -File app\scripts\ci.ps1
# The release gate stays the full run: `uv run pytest` in app\backend (with the models), `npm run e2e` in app\frontend.
$ErrorActionPreference = "Stop"
$app = Split-Path -Parent $PSScriptRoot
$failed = @()

# Windows Smart App Control sometimes blocks a native module for one run (black, mypy, sentencepiece and fasttext have
# each been blocked once, then loaded). A step whose output names that block runs once more before it counts as failed.
$blockedText = "An Application Control policy has blocked this file"

function Step([string]$name, [scriptblock]$command) {
    Write-Host "== $name" -ForegroundColor Cyan
    for ($try = 1; $try -le 2; $try++) {
        $script:blocked = $false
        $ErrorActionPreference = "Continue"  # stderr lines of a native command are output here, not errors
        & $command 2>&1 | ForEach-Object {
            $line = "$_"
            if ($line.Contains($blockedText)) { $script:blocked = $true }
            Write-Host $line
        }
        $code = $LASTEXITCODE
        $ErrorActionPreference = "Stop"
        if ($code -eq 0) { return }
        if (-not $script:blocked -or $try -eq 2) { break }
        Write-Host "Smart App Control blocked a file during '$name'; running it once more." -ForegroundColor Yellow
    }
    $script:failed += $name
    Write-Host "FAILED: $name" -ForegroundColor Red
}

Push-Location (Join-Path $app "backend")
try {
    $py = ".venv\Scripts\python.exe"
    Step "ruff" { & $py -m ruff check wele tests }
    Step "mypy (all of wele)" { & $py -m mypy }
    Step "contract types" { & $py -m wele.cli contracts check }
    Step "backend tests (not live)" { & $py -m pytest -q -p no:cacheprovider -m "not live" }
    # find_spec prints nothing, so Windows PowerShell 5.1 does not turn stderr into a terminating error here
    & $py -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('pip_audit') else 1)"
    # The user accepted setuptools 81's three advisories on 2026-12-02 (R25): they concern building and installing packages,
    # torch pins setuptools<82, and nothing WeLe runs loads setuptools. Any other finding still fails the gate.
    $accepted = @("--ignore-vuln", "PYSEC-2026-3447", "--ignore-vuln", "GHSA-xmj3-9gf7-h52w")
    if ($LASTEXITCODE -eq 0) { Step "pip-audit" { & $py -m pip_audit @accepted } } else { Write-Host "== pip-audit: not installed, skipped" }
} finally { Pop-Location }

Push-Location (Join-Path $app "frontend")
try {
    Step "tsc" { npx tsc --noEmit }
    Step "frontend tests" { npx vitest run }
    Step "npm audit (runtime dependencies)" { npm audit --omit=dev }
} finally { Pop-Location }

if ($failed.Count -gt 0) { Write-Host ("Failed: " + ($failed -join ", ")) -ForegroundColor Red; exit 1 }
Write-Host "All quality gates passed." -ForegroundColor Green
