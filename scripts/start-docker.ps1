$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $projectRoot
try {
    $dockerBin = 'D:\commonApps\Docker\app\resources\bin'
    if (Test-Path -LiteralPath (Join-Path $dockerBin 'docker.exe')) { $env:PATH = $dockerBin + ';' + $env:PATH }
    if (-not (Test-Path -LiteralPath '.env')) { Copy-Item -LiteralPath '.env.example' -Destination '.env' }
    $dockerPath = (Get-Command docker.exe -ErrorAction Stop).Source
    $dockerProbe = New-Object System.Diagnostics.Process
    $dockerProbe.StartInfo.FileName = $dockerPath
    $dockerProbe.StartInfo.Arguments = 'info --format {{.ServerVersion}}'
    $dockerProbe.StartInfo.UseShellExecute = $false
    $dockerProbe.StartInfo.CreateNoWindow = $true
    $dockerProbe.StartInfo.RedirectStandardOutput = $true
    $dockerProbe.StartInfo.RedirectStandardError = $true
    try {
        [void]$dockerProbe.Start()
        if (-not $dockerProbe.WaitForExit(20000)) {
            $dockerProbe.Kill()
            $dockerProbe.WaitForExit()
            throw 'Docker engine is not responding. After first installation, restart Windows and open Docker Desktop from the Start menu.'
        }
        if ($dockerProbe.ExitCode -ne 0) {
            Write-Host $dockerProbe.StandardError.ReadToEnd()
            throw 'Start Docker Desktop in Linux containers mode. A new WSL installation may require a Windows restart.'
        }
        Write-Host $dockerProbe.StandardOutput.ReadToEnd()
    } finally { $dockerProbe.Dispose() }
    docker compose up --build -d
    if ($LASTEXITCODE -ne 0) { throw 'Docker build/start failed. Run docker compose logs init api.' }
    Write-Host 'Open http://localhost:8000 after the init container completes.'
} finally { Pop-Location }
