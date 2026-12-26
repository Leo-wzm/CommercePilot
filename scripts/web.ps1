# Select a supported Node installation for this process only.
function Get-CommercePilotNpm {
    $candidates = @(Get-Command node.exe -CommandType Application -All -ErrorAction SilentlyContinue)
    foreach ($candidate in $candidates) {
        $bin = Split-Path -Parent $candidate.Source
        $npm = Join-Path $bin 'npm.cmd'
        if (-not (Test-Path -LiteralPath $npm -PathType Leaf)) { continue }
        $versionText = & $candidate.Source -p 'process.versions.node'
        if ($LASTEXITCODE -ne 0) { continue }
        $version = [version]$versionText
        if (($version.Major -eq 22 -and $version.Minor -ge 12) -or $version.Major -eq 24) {
            if (($env:PATH -split ';')[0] -ne $bin) { $env:PATH = $bin + ';' + $env:PATH }
            return $npm
        }
    }
    throw 'Install Node.js 24 (or Node.js 22.12+ in the 22.x line) with npm.'
}

function Build-CommercePilotWeb {
    param([string]$Root)
    $npm = Get-CommercePilotNpm
    Push-Location -LiteralPath (Join-Path $Root 'frontend')
    try {
        if (-not (Test-Path -LiteralPath 'node_modules\.bin\vite.cmd')) {
            & $npm ci --no-audit --no-fund
            if ($LASTEXITCODE -ne 0) { throw 'npm ci failed.' }
        }
        & $npm run build
        if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
    } finally { Pop-Location }
}
