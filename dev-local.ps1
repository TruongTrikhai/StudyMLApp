$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$studioUrl = 'http://127.0.0.1:5173'
$backendUrl = 'http://127.0.0.1:8000'

function Test-StudioFrontend {
    try {
        $page = Invoke-WebRequest -UseBasicParsing -Uri "$studioUrl/" -TimeoutSec 2
        return ($page.Content -match '<title>AI &amp; ML Visualization Studio</title>')
    } catch {
        return $false
    }
}

function Test-StudioBackend([string]$baseUrl) {
    try {
        $health = Invoke-RestMethod -Uri "$baseUrl/api/health" -TimeoutSec 2
        return ($health.service -eq 'ml-viz-backend' -and $health.status -eq 'ok')
    } catch {
        return $false
    }
}

function Assert-ChildRunning($process, [string]$service) {
    if ($null -ne $process -and $process.HasExited) {
        Get-Content -LiteralPath (Join-Path $logDir "$service.err.log") -Tail 12
        throw "$service stopped. See .local-run/ for details."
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
    $launchLock = [Threading.Mutex]::new($false, 'Local\MLVizStudio-5173-8000')
    try { $ownsLaunchLock = $launchLock.WaitOne(0) }
    catch [System.Threading.AbandonedMutexException] { $ownsLaunchLock = $true }
    if (-not $ownsLaunchLock) {
        Write-Host "Another Studio launcher is starting services. Check its terminal for status. Studio URL: $studioUrl/"
        return
    }
    $backendRunning = Test-LocalPort 8000
    $frontendRunning = Test-LocalPort 5173
    if ($backendRunning -and -not (Test-StudioBackend $backendUrl)) {
        throw "Port 8000 is occupied and $backendUrl/api/health did not identify a healthy Studio backend."
    }
    if ($frontendRunning -and -not (Test-StudioFrontend)) {
        throw "Port 5173 is occupied and $studioUrl/ did not return the Studio frontend."
    }
    if ($backendRunning -and $frontendRunning) {
        if (-not (Test-StudioBackend $studioUrl)) { throw "Studio's frontend could not reach the backend through $studioUrl/api/health." }
        Write-Host "Studio is already running. Open $studioUrl/"
        return
    }

    if ($backendRunning) {
        Write-Host 'Reusing the Studio backend on port 8000. Starting frontend.'
        & node.exe --run setup -- frontend
    } elseif ($frontendRunning) {
        Write-Host 'Reusing the Studio frontend on port 5173. Starting backend.'
        & node.exe --run setup -- backend
    } else {
        & node.exe --run setup
    }
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }

    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    if (-not $backendRunning) {
        $backend = Start-Process -FilePath (Join-Path $root 'backend\.venv\Scripts\python.exe') `
            -ArgumentList '-m','uvicorn','app.main:app','--host','127.0.0.1','--port','8000','--reload','--reload-dir','app' `
            -WorkingDirectory (Join-Path $root 'backend') -WindowStyle Hidden -PassThru `
            -RedirectStandardOutput (Join-Path $logDir 'backend.out.log') -RedirectStandardError (Join-Path $logDir 'backend.err.log')
    }
    if (-not $frontendRunning) {
        $frontend = Start-Process -FilePath (Get-Command node.exe).Source `
            -ArgumentList 'node_modules/vite/bin/vite.js' `
            -WorkingDirectory (Join-Path $root 'frontend') -WindowStyle Hidden -PassThru `
            -RedirectStandardOutput (Join-Path $logDir 'frontend.out.log') -RedirectStandardError (Join-Path $logDir 'frontend.err.log')
    }

    $deadline = [DateTime]::UtcNow.AddSeconds(30)
    # Only ask Vite to proxy the health check once Python can answer it.
    while (-not ((Test-StudioBackend $backendUrl) -and (Test-StudioFrontend) -and (Test-StudioBackend $studioUrl))) {
        Assert-ChildRunning $backend 'backend'
        Assert-ChildRunning $frontend 'frontend'
        if ([DateTime]::UtcNow -ge $deadline) { throw 'Studio did not become ready within 30 seconds. See .local-run/.' }
        Start-Sleep -Milliseconds 250
    }
    $launchLock.ReleaseMutex()
    $ownsLaunchLock = $false
    Write-Host "Studio  $studioUrl/"
    Write-Host "Health  $backendUrl/api/health"
    Write-Host 'Press Ctrl+C to stop the services started by this terminal. Logs are in .local-run/'
    while ($true) {
        Assert-ChildRunning $backend 'backend'
        Assert-ChildRunning $frontend 'frontend'
        Start-Sleep -Milliseconds 250
    }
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
