param([switch]$LocalDemo, [switch]$Offline)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $projectRoot
try {
    if (-not (Get-Command docker.exe -ErrorAction SilentlyContinue)) {
        foreach ($directory in @((Join-Path $env:ProgramFiles 'Docker\Docker\resources\bin'), 'D:\commonApps\Docker\app\resources\bin')) {
            if (Test-Path -LiteralPath (Join-Path $directory 'docker.exe')) {
                $env:PATH = $directory + ';' + $env:PATH
                break
            }
        }
    }
    if (-not (Test-Path -LiteralPath '.env')) {
        # First launch is a loopback-only demo. Never override an existing file.
        $template = [IO.File]::ReadAllText((Join-Path $projectRoot '.env.example'))
        $demo = $template -replace '(?m)^DEMO_CUSTOMER=false(?=\r?$)', 'DEMO_CUSTOMER=true'
        if ($demo -ceq $template) { throw 'Missing explicit demo setting in .env.example.' }
        $outputPath = Join-Path $projectRoot '.env'
        $stream = [IO.File]::Open($outputPath, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write)
        try {
            $bytes = [Text.Encoding]::UTF8.GetBytes($demo)
            $stream.Write($bytes, 0, $bytes.Length)
        } finally { $stream.Dispose() }
        Write-Host 'Created local demo configuration for u_demo. Keep the application on loopback.'
    }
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
    # Compose overrides are explicit for this launch. Nothing is persisted to
    # .env, and a configured customer-token map still supersedes demo users.
    $composeArgs = @('compose', '-f', 'docker-compose.yml')
    if ($LocalDemo) { $composeArgs += @('-f', 'compose.demo.yaml') }
    if ($Offline) { $composeArgs += @('-f', 'compose.offline.yaml') }
    docker @composeArgs up --build -d --wait --wait-timeout 360
    if ($LASTEXITCODE -ne 0) { throw 'Docker build/start failed. Run docker compose logs init api.' }
    Write-Host 'Open http://127.0.0.1:18064 . A 401 means the existing configuration requires authentication.'
} finally { Pop-Location }
