$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$studioUrl = 'http://127.0.0.1:5173'

function Test-StudioReady {
    try {
        $page = Invoke-WebRequest -UseBasicParsing -Uri "$studioUrl/" -TimeoutSec 2
        if ($page.Content -notmatch '<title>AI &amp; ML Visualization Studio</title>') { return $false }
        $health = Invoke-RestMethod -Uri "$studioUrl/api/health" -TimeoutSec 2
        return ($health.service -eq 'ml-viz-backend' -and $health.status -eq 'ok')
    } catch {
        return $false
    }
}

function Test-LocalPort([int]$port) {
    $client = [Net.Sockets.TcpClient]::new()
    try {
        return ($client.ConnectAsync('127.0.0.1', $port).Wait(500) -and $client.Connected)
    } catch [System.AggregateException] {
        return $false
    } finally {
        $client.Dispose()
    }
}

$backend = $null
$frontend = $null
$logDir = Join-Path $root '.local-run'
Push-Location -LiteralPath $root
$ownsLaunchLock = $false
$launchLock = $null
try {
    $launchLock = [Threading.Mutex]::new($true, 'Local\MLVizStudio-5173-8000', [ref]$ownsLaunchLock)
    $occupied = @(5173, 8000 | Where-Object { Test-LocalPort $_ })
    if ($occupied.Count -eq 2 -and (Test-StudioReady)) {
        Write-Host "Studio is already running. Open $studioUrl/"
        return
    }
    if (-not $ownsLaunchLock) {
        Write-Host "Another Studio launcher is active. Check its terminal for status. Studio URL: $studioUrl/"
        return
    }
    if ($occupied.Count) {
        throw "Port(s) $($occupied -join ', ') already in use and Studio is not ready. Check the process using each port before retrying."
    }

    $uv = Get-Command uv.exe -CommandType Application -ErrorAction SilentlyContinue
    if ($uv) {
        $uvPath = $uv.Source
    } else {
        $uvPath = Join-Path $root '.tools\Scripts\uv.exe'
        if (-not (Test-Path -LiteralPath $uvPath)) { throw 'Install uv and run this script again.' }
    }
    $pnpm = Get-Command pnpm.cmd,pnpm.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($pnpm) {
        & $pnpm.Source install --frozen-lockfile
    } else {
        & corepack.cmd pnpm install --frozen-lockfile
    }
    if ($LASTEXITCODE -ne 0) { throw 'Frontend dependency installation failed.' }
    & $uvPath sync --locked --project backend
    if ($LASTEXITCODE -ne 0) { throw 'Backend dependency installation failed.' }

    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    $backend = Start-Process -FilePath (Join-Path $root 'backend\.venv\Scripts\python.exe') `
        -ArgumentList '-m','uvicorn','app.main:app','--host','127.0.0.1','--port','8000','--reload','--reload-dir','app' `
        -WorkingDirectory (Join-Path $root 'backend') -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $logDir 'backend.out.log') -RedirectStandardError (Join-Path $logDir 'backend.err.log')
    $frontend = Start-Process -FilePath (Get-Command node.exe).Source `
        -ArgumentList 'node_modules/vite/bin/vite.js' `
        -WorkingDirectory (Join-Path $root 'frontend') -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $logDir 'frontend.out.log') -RedirectStandardError (Join-Path $logDir 'frontend.err.log')

    Write-Host 'Studio  http://127.0.0.1:5173'
    Write-Host 'Health  http://127.0.0.1:8000/api/health'
    Write-Host 'Press Ctrl+C to stop both services. Logs are in .local-run/'
    while (-not $backend.HasExited -and -not $frontend.HasExited) {
        Start-Sleep -Milliseconds 250
    }
    $service = if ($backend.HasExited) { 'backend' } else { 'frontend' }
    Get-Content -LiteralPath (Join-Path $logDir "$service.err.log") -Tail 12
    throw "$service stopped. See .local-run/ for details."
} finally {
    foreach ($child in @($frontend, $backend)) {
        if ($null -ne $child -and -not $child.HasExited) {
            & taskkill.exe /PID $child.Id /T /F | Out-Null
        }
    }
    Pop-Location
    if ($ownsLaunchLock) { $launchLock.ReleaseMutex() }
    if ($null -ne $launchLock) { $launchLock.Dispose() }
}
