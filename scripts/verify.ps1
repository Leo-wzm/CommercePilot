param([switch]$Integration)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $projectRoot
try {
    $pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
    if ($Integration -and (-not $env:TEST_POSTGRES_URL -or -not $env:TEST_QDRANT_URL)) { throw 'Set TEST_POSTGRES_URL and TEST_QDRANT_URL for real integration checks.' }
    New-Item -ItemType Directory -Force -Path '.test-tmp' | Out-Null
    & $pythonPath -m ruff check .
    if ($LASTEXITCODE -ne 0) { throw 'Ruff lint failed.' }
    & $pythonPath -m ruff format --check .
    if ($LASTEXITCODE -ne 0) { throw 'Ruff format failed.' }
    & $pythonPath -m mypy
    if ($LASTEXITCODE -ne 0) { throw 'Mypy failed.' }
    & $pythonPath -m pytest -q --tb=short --basetemp .test-tmp/verify --cov=app --cov=eval --cov-fail-under=70 --cov-report=term:skip-covered
    if ($LASTEXITCODE -ne 0) { throw 'Backend tests failed.' }
    $portableNode = Join-Path $projectRoot '.tools\node'
    if (Test-Path -LiteralPath (Join-Path $portableNode 'node.exe')) { $env:PATH = $portableNode + ';' + $env:PATH }
    Push-Location -LiteralPath 'frontend'
    try {
        npm run build
        if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
        npm test
        if ($LASTEXITCODE -ne 0) { throw 'Frontend tests failed.' }
    } finally { Pop-Location }
    if (-not $Integration) { Write-Host 'Real database tests require the integration environment variables; check the skipped test count.' }
    Write-Host 'Verification completed.'
} finally { Pop-Location }
