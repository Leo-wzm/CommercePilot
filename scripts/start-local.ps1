param([ValidateRange(1,65535)][int]$Port = 8000, [switch]$LocalModels, [switch]$RebuildWeb)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot 'web.ps1')
$originalPath = $env:PATH
$embedding = $env:LOCAL_EMBEDDING_ENABLED
$rerank = $env:CROSS_ENCODER_ENABLED
Push-Location -LiteralPath $projectRoot
try {
    $pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $pythonPath)) {
        python -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Python 3.11 or later is required.' }
    }
    & $pythonPath -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"
    if ($LASTEXITCODE -ne 0) { throw 'Use Python 3.11 or newer to create .venv.' }

    # A pre-existing venv may be empty or only contain development extras.
    $extra = if ($LocalModels) { 'dev,rerank' } else { 'dev' }
    $check = @'
import importlib.metadata as metadata, sys, tomllib, re
with open("pyproject.toml", "rb") as file:
    project = tomllib.load(file)["project"]
dependencies = list(project["dependencies"])
for extra in sys.argv[1].split(","):
    dependencies += project["optional-dependencies"][extra]
for entry in dependencies:
    try:
        metadata.version(re.split(r"[\s<>=!~;\[]", entry, maxsplit=1)[0])
    except metadata.PackageNotFoundError:
        sys.exit(1)
'@
    $check | & $pythonPath -B - $extra
    if ($LASTEXITCODE -ne 0) {
        $uv = Get-Command uv.exe -CommandType Application -ErrorAction SilentlyContinue
        if ($uv) {
            $options = @('sync', '--inexact', '--locked', '--extra', 'dev')
            if ($LocalModels) { $options += @('--extra', 'rerank') }
            & $uv.Source @options
        } else {
            & $pythonPath -c "import importlib.util,sys;sys.exit(0 if importlib.util.find_spec('pip') else 1)"
            if ($LASTEXITCODE -ne 0) {
                & $pythonPath -m ensurepip
                if ($LASTEXITCODE -ne 0) { throw 'Install uv or enable pip in .venv.' }
            }
            & $pythonPath -m pip install -e ".[$extra]"
        }
        if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
    }
    if (-not (Test-Path -LiteralPath '.env')) { Copy-Item -LiteralPath '.env.example' -Destination '.env' }
    $env:LOCAL_EMBEDDING_ENABLED = if ($LocalModels) { 'true' } else { 'false' }
    $env:CROSS_ENCODER_ENABLED = if ($LocalModels) { 'true' } else { 'false' }
    if ($RebuildWeb -or -not (Test-Path -LiteralPath 'frontend\dist\index.html')) {
        Build-CommercePilotWeb -Root $projectRoot
    }
    & $pythonPath -m app.cli init --seed
    if ($LASTEXITCODE -ne 0) { throw 'Database or knowledge initialization failed.' }
    Write-Host "Open http://127.0.0.1:$Port . Press Ctrl+C to stop."
    & $pythonPath -m uvicorn app.asgi:app --host 127.0.0.1 --port $Port
    if ($LASTEXITCODE -ne 0) { throw "API exited with status $LASTEXITCODE. Check port $Port and startup logs." }
} finally {
    $env:PATH = $originalPath
    $env:LOCAL_EMBEDDING_ENABLED = $embedding
    $env:CROSS_ENCODER_ENABLED = $rerank
    Pop-Location
}
