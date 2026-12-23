param([int]$Port = 8000, [switch]$LocalModels, [switch]$RebuildWeb)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $projectRoot
try {
    $pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $pythonPath)) {
        python -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Python 3.11 or later is required.' }
        & $pythonPath -m pip install -e '.[dev]'
        if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
    }
    if (-not (Test-Path -LiteralPath '.env')) { Copy-Item -LiteralPath '.env.example' -Destination '.env' }
    $env:LOCAL_EMBEDDING_ENABLED = if ($LocalModels) { 'true' } else { 'false' }
    $env:CROSS_ENCODER_ENABLED = if ($LocalModels) { 'true' } else { 'false' }
    if ($RebuildWeb -or -not (Test-Path -LiteralPath 'frontend\dist\index.html')) {
        $portableNode = Join-Path $projectRoot '.tools\node'
        if (Test-Path -LiteralPath (Join-Path $portableNode 'node.exe')) { $env:PATH = $portableNode + ';' + $env:PATH }
        Push-Location -LiteralPath 'frontend'
        try {
            npm ci --no-audit --no-fund
            if ($LASTEXITCODE -ne 0) { throw 'Frontend dependency installation failed.' }
            npm run build
            if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
        } finally { Pop-Location }
    }
    & $pythonPath -m app.cli init --seed
    if ($LASTEXITCODE -ne 0) { throw 'Database or knowledge initialization failed.' }
    Write-Host "Open http://127.0.0.1:$Port . Press Ctrl+C to stop."
    & $pythonPath -m uvicorn app.asgi:app --host 127.0.0.1 --port $Port
} finally { Pop-Location }
