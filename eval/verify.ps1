param([switch]$Integration, [switch]$Browser)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
. (Join-Path $projectRoot 'scripts\web.ps1')
$previous = @{}
foreach ($key in @('PATH','TEST_POSTGRES_URL','TEST_QDRANT_URL','PYTHONDONTWRITEBYTECODE','PYTHONUTF8','E2E_PYTHON','COVERAGE_FILE')) {
    $previous[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
}
Push-Location -LiteralPath $projectRoot
try {
    $pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $pythonPath -PathType Leaf)) {
        throw 'Set up the dev environment first. Run uv sync --locked --extra dev from the project root.'
    }
    if ($Integration) {
        if (-not $env:TEST_POSTGRES_URL -or -not $env:TEST_QDRANT_URL) {
            throw 'Set TEST_POSTGRES_URL and TEST_QDRANT_URL for the isolated integration services.'
        }
    } else {
        $env:TEST_POSTGRES_URL = $null
        $env:TEST_QDRANT_URL = $null
    }
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:PYTHONUTF8 = '1'
    $env:E2E_PYTHON = $pythonPath
    $env:COVERAGE_FILE = 'eval/.tmp/.coverage'
    & $pythonPath -m ruff check .
    if ($LASTEXITCODE -ne 0) { throw 'Ruff lint failed.' }
    & $pythonPath -m ruff format --check .
    if ($LASTEXITCODE -ne 0) { throw 'Ruff format failed.' }
    & $pythonPath -m mypy
    if ($LASTEXITCODE -ne 0) { throw 'Mypy failed.' }
    & $pythonPath -m pytest -q -rs --tb=short --cov=app --cov=eval --cov-fail-under=70 --cov-report=term:skip-covered
    if ($LASTEXITCODE -ne 0) { throw 'Backend tests failed.' }
    Build-CommercePilotWeb -Root $projectRoot
    $npm = Get-CommercePilotNpm
    & $npm --prefix frontend test
    if ($LASTEXITCODE -ne 0) { throw 'Frontend tests failed.' }
    if ($Browser) {
        & $npm --prefix frontend run test:e2e
        if ($LASTEXITCODE -ne 0) { throw 'Browser tests failed.' }
    }
    if (-not $Integration) { Write-Host 'Database integration disabled. Use -Integration with isolated services to include those cases.' }
    Write-Host 'Verification completed.'
} finally {
    foreach ($key in $previous.Keys) { [Environment]::SetEnvironmentVariable($key, $previous[$key], 'Process') }
    Pop-Location
}
