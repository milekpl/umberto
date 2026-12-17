#Requires -Version 5.1
<#
.SYNOPSIS
    Umberto one-shot installer for Windows.

.DESCRIPTION
    Installs all dependencies (Python, Git, Docker Desktop, Qdrant) and
    registers the Streamlit UI to start automatically. The indexing worker
    starts at logon via Task Scheduler by default; the legacy pywin32
    Windows Service host is only used with -PreferService.

    Safe to re-run — every step is idempotent.

.PARAMETER RepoUrl
    Git URL to clone when no existing checkout is detected.
    Default: https://github.com/milekpl/umberto

.PARAMETER InstallDir
    Where to clone the repo when no existing checkout is detected.
    Default: $env:LOCALAPPDATA\Umberto\app

.PARAMETER QdrantPort
    Host port for Qdrant. Change if 6333 is already in use.
    Default: 6333

.PARAMETER SkipGpu
    Skip the GPU torch reinstall reminder.

.PARAMETER PreferService
    Use the legacy pywin32 Windows Service (UmbertoIndexer) for the indexing
    worker instead of the default Task Scheduler logon task. Falls back to
    Task Scheduler if the service install fails. In the default path any
    existing service registration is removed (stale registrations caused
    exit-1077 confusion and risk two workers fighting over the Tantivy
    writer lock).

.EXAMPLE
    # Run from PowerShell (will self-elevate to Admin):
    Set-ExecutionPolicy Bypass -Scope Process -Force
    .\scripts\install\install_windows.ps1
#>
[CmdletBinding()]
param(
    [string]$RepoUrl   = "https://github.com/milekpl/umberto",
    [string]$InstallDir = "$env:LOCALAPPDATA\Umberto\app",
    [int]   $QdrantPort = 6333,
    [switch]$SkipGpu,
    [switch]$PreferService
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

function Write-Step([string]$msg) {
    Write-Host ""
    Write-Host "--- $msg ---" -ForegroundColor Cyan
}

function Write-Ok([string]$msg)   { Write-Host "  OK  $msg" -ForegroundColor Green }
function Write-Warn([string]$msg) { Write-Host "  WARN $msg" -ForegroundColor Yellow }
function Write-Fail([string]$msg) { Write-Host "  FAIL $msg" -ForegroundColor Red }

function Refresh-Path {
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" +
                [System.Environment]::GetEnvironmentVariable("Path","User")
}

function Invoke-Winget([string[]]$args) {
    $result = winget @args 2>&1
    if ($LASTEXITCODE -notin @(0, -1978335189)) {   # -1978335189 = already installed
        throw "winget failed (exit $LASTEXITCODE): $result"
    }
}

# ---------------------------------------------------------------------------
# Step 0: Self-elevate to Administrator
# ---------------------------------------------------------------------------

function Assert-Admin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    $p  = [Security.Principal.WindowsPrincipal]$id
    if (-not $p.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        Write-Warn "Not running as Administrator. Re-launching elevated..."
        $quotedScript = '"' + $MyInvocation.ScriptName + '"'
        $argString = "-ExecutionPolicy Bypass -File $quotedScript"
        # Forward original parameters
        $PSBoundParameters.GetEnumerator() | ForEach-Object {
            if ($_.Value -is [switch]) {
                if ($_.Value) { $argString += " -$($_.Key)" }
            } else {
                $argString += " -$($_.Key) `"$($_.Value)`""
            }
        }
        Start-Process powershell -ArgumentList $argString -Verb RunAs
        exit
    }
    Write-Ok "Running as Administrator."
}

# ---------------------------------------------------------------------------
# Step 1: Locate or clone repo
# ---------------------------------------------------------------------------

function Get-ProjectRoot {
    # If the script lives inside an existing checkout, use that.
    $candidate = (Resolve-Path "$PSScriptRoot\..\..").Path
    if (Test-Path "$candidate\src\config.py") {
        Write-Ok "Using existing checkout at $candidate"
        return $candidate
    }
    # Otherwise clone into $InstallDir
    if (Test-Path "$InstallDir\src\config.py") {
        Write-Ok "Repo already present at $InstallDir — pulling latest."
        git -C $InstallDir pull --ff-only
        return $InstallDir
    }
    Write-Step "Cloning repo"
    New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
    git clone $RepoUrl $InstallDir
    return $InstallDir
}

# ---------------------------------------------------------------------------
# Step 2: winget guard
# ---------------------------------------------------------------------------

function Assert-Winget {
    Write-Step "Checking winget"
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        Write-Fail "winget is not installed."
        Write-Host "  Install it from: https://aka.ms/getwinget" -ForegroundColor Yellow
        Write-Host "  Then re-run this script." -ForegroundColor Yellow
        exit 1
    }
    Write-Ok "winget found."
}

# ---------------------------------------------------------------------------
# Step 3: Python 3.11+
# ---------------------------------------------------------------------------

function Ensure-Python {
    Write-Step "Python 3.11+"
    $py = Get-Command python -ErrorAction SilentlyContinue
    if ($py) {
        $ver = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
        $parts = $ver -split '\.'
        if ([int]$parts[0] -ge 3 -and [int]$parts[1] -ge 11) {
            Write-Ok "Python $ver already installed."
            return
        }
    }
    Write-Host "  Installing Python 3.11 via winget..."
    Invoke-Winget @("install","--id","Python.Python.3.11","--source","winget",
                    "--accept-package-agreements","--accept-source-agreements","--silent")
    Refresh-Path
    Write-Ok "Python 3.11 installed."
}

# ---------------------------------------------------------------------------
# Step 4: Git
# ---------------------------------------------------------------------------

function Ensure-Git {
    Write-Step "Git"
    if (Get-Command git -ErrorAction SilentlyContinue) { Write-Ok "Git already installed."; return }
    Invoke-Winget @("install","--id","Git.Git","--source","winget",
                    "--accept-package-agreements","--accept-source-agreements","--silent")
    Refresh-Path
    Write-Ok "Git installed."
}

# ---------------------------------------------------------------------------
# Step 5: Virtual environment + dependencies
# ---------------------------------------------------------------------------

function Ensure-Venv([string]$root) {
    Write-Step "Python virtual environment"
    $venvPy  = "$root\.venv\Scripts\python.exe"
    $venvPip = "$root\.venv\Scripts\pip.exe"

    if (-not (Test-Path $venvPy)) {
        Write-Host "  Creating .venv..."
        py -3.11 -m venv "$root\.venv"
    } else {
        Write-Ok ".venv already exists."
    }

    Write-Host "  Installing requirements..."
    & $venvPip install --upgrade pip --quiet
    & $venvPip install -r "$root\requirements.txt"

    # pywin32 post-install hook (required for service registration)
    Write-Host "  Running pywin32 post-install..."
    & $venvPy -m pywin32_postinstall -install 2>$null
    Write-Ok "Dependencies installed."

    if (-not $SkipGpu) {
        Write-Host ""
        Write-Host "  NOTE: torch was installed from PyPI (CPU-only build)." -ForegroundColor Yellow
        Write-Host "  For NVIDIA GPU acceleration, run after this script:" -ForegroundColor Yellow
        Write-Host "    $root\.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121" -ForegroundColor Yellow
    }
}

# ---------------------------------------------------------------------------
# Step 6: WSL2 (required by Docker Desktop on Windows Home)
# ---------------------------------------------------------------------------

function Ensure-WSL2 {
    Write-Step "WSL2"
    $wslStatus = wsl --status 2>&1
    if ($LASTEXITCODE -eq 0) { Write-Ok "WSL2 already installed."; return }
    Write-Host "  Installing WSL2 (required by Docker Desktop on Windows Home)..."
    wsl --install --no-distribution
    Write-Warn "WSL2 installed. A REBOOT may be required before Docker Desktop can start."
    Write-Host "  After rebooting, re-run this script." -ForegroundColor Yellow
    $reboot = Read-Host "  Reboot now? [y/N]"
    if ($reboot -match '^[yY]') { Restart-Computer -Force }
}

# ---------------------------------------------------------------------------
# Step 7: Docker Desktop
# ---------------------------------------------------------------------------

function Ensure-DockerDesktop {
    Write-Step "Docker Desktop"
    if (Get-Command docker -ErrorAction SilentlyContinue) {
        Write-Ok "Docker already installed."
        return
    }
    Write-Host "  Installing Docker Desktop via winget (this may take a few minutes)..."
    Invoke-Winget @("install","--id","Docker.DockerDesktop",
                    "--accept-package-agreements","--accept-source-agreements")
    Refresh-Path
    Write-Ok "Docker Desktop installed."
    Write-Warn "Docker Desktop may need to be opened manually the first time to accept the license."
    Start-Process "C:\Program Files\Docker\Docker\Docker Desktop.exe" -ErrorAction SilentlyContinue
}

# ---------------------------------------------------------------------------
# Step 8: Wait for Docker daemon
# ---------------------------------------------------------------------------

function Wait-ForDocker {
    Write-Step "Waiting for Docker daemon"
    $maxWait = 120
    $elapsed = 0
    while ($elapsed -lt $maxWait) {
        $out = docker info 2>&1
        if ($LASTEXITCODE -eq 0) { Write-Ok "Docker daemon is running."; return }
        Start-Sleep -Seconds 5
        $elapsed += 5
        Write-Host "  Still waiting... ($elapsed/$maxWait s)"
    }
    Write-Fail "Docker did not start within $maxWait seconds."
    Write-Host "  Start Docker Desktop manually, then re-run this script." -ForegroundColor Yellow
    exit 1
}

# ---------------------------------------------------------------------------
# Step 9: Pull Qdrant image + start container
# ---------------------------------------------------------------------------

function Ensure-QdrantContainer {
    Write-Step "Qdrant container"

    # Check port collision
    $portInUse = netstat -ano 2>$null | Select-String ":$QdrantPort "
    if ($portInUse -and -not (docker ps --filter "name=^umberto-qdrant$" --format "{{.Names}}" 2>$null | Select-String "umberto-qdrant")) {
        Write-Fail "Port $QdrantPort is already in use by another process."
        Write-Host "  Pass -QdrantPort <port> to use a different port." -ForegroundColor Yellow
        exit 1
    }

    Write-Host "  Pulling qdrant/qdrant:v1.16.3..."
    docker pull qdrant/qdrant:v1.16.3
    if ($LASTEXITCODE -ne 0) { throw "docker pull failed (exit $LASTEXITCODE)" }

    $existing = docker ps -a --filter "name=^umberto-qdrant$" --format "{{.Names}}" 2>$null
    if ($existing -match "umberto-qdrant") {
        $running = docker ps --filter "name=^umberto-qdrant$" --format "{{.Names}}" 2>$null
        if ($running -match "umberto-qdrant") {
            Write-Ok "Container already running."
            return
        }
        Write-Host "  Starting existing container..."
        docker start umberto-qdrant
        Write-Ok "Container started."
        return
    }

    docker run -d `
        --name umberto-qdrant `
        -p "${QdrantPort}:6333" `
        -v umberto-qdrant-storage:/qdrant/storage `
        --restart always `
        qdrant/qdrant:v1.16.3 | Out-Null
    Write-Ok "Qdrant container created and started on port $QdrantPort."
}

# ---------------------------------------------------------------------------
# Step 10: Detect APP_DATA_DIR + create + migrate
# ---------------------------------------------------------------------------

function Ensure-DataDir([string]$root) {
    Write-Step "Data directory"
    Push-Location $root
    $dataDir = & "$root\.venv\Scripts\python.exe" -c "from src.config import APP_DATA_DIR; print(APP_DATA_DIR)"
    Pop-Location

    Write-Host "  APP_DATA_DIR = $dataDir"
    if (-not (Test-Path $dataDir)) {
        New-Item -ItemType Directory -Path $dataDir -Force | Out-Null
        Write-Ok "Created $dataDir"
    } else {
        Write-Ok "Already exists."
    }

    # Migrate old ./data/ layout if present
    $oldData = "$root\data"
    if (Test-Path $oldData) {
        Write-Host "  Old ./data/ found — running migration..."
        Push-Location $root
        & "$root\.venv\Scripts\python.exe" scripts\migrate_data_dir.py --confirm
        Pop-Location
    }

    return $dataDir
}

# ---------------------------------------------------------------------------
# Step 11: Install worker (Task Scheduler by default; Windows Service opt-in)
# ---------------------------------------------------------------------------

function Install-Worker([string]$root) {
    Write-Step "Indexing worker"

    $taskName  = "UmbertoIndexerWorker"
    $workerExe = "`"$root\.venv\Scripts\python.exe`""
    $workerArg = "-m src.worker.indexing_worker"

    # The pywin32 Windows Service host is LEGACY: the worker is a plain
    # process (Task Scheduler restarts it at logon; the GUI can also spawn
    # it detached). Default path removes any existing service registration;
    # -PreferService keeps the old service-first behavior.
    $svc = Get-Service -Name "UmbertoIndexer" -ErrorAction SilentlyContinue

    if ($PreferService) {
        try {
            Push-Location $root
            # Remove stale registration (ignore errors)
            & "$root\.venv\Scripts\python.exe" scripts\service_windows.py remove 2>$null
            & "$root\.venv\Scripts\python.exe" scripts\service_windows.py install
            Start-Service UmbertoIndexer -ErrorAction Stop
            Pop-Location
            Write-Ok "Windows Service 'UmbertoIndexer' installed and started."
            # Avoid a second worker: drop the Task Scheduler task if present.
            Unregister-ScheduledTask -TaskName $taskName -Confirm:$false -ErrorAction SilentlyContinue
            return
        } catch {
            Pop-Location -ErrorAction SilentlyContinue
            Write-Warn "Windows Service install failed: $_"
            Write-Host "  Falling back to Task Scheduler..." -ForegroundColor Yellow
        }
    } elseif ($svc) {
        Write-Warn "Legacy 'UmbertoIndexer' service found — removing it."
        try {
            if ($svc.Status -eq "Running") { Stop-Service -Name "UmbertoIndexer" -Force }
            Push-Location $root
            & "$root\.venv\Scripts\python.exe" scripts\service_windows.py remove 2>$null
            Pop-Location
            $null = sc.exe delete UmbertoIndexer
            Write-Ok "Legacy service registration removed."
        } catch {
            Write-Warn "Could not fully remove the legacy service: $_"
        }
    }

    # Default: Task Scheduler (ONLOGON, runs as current user)
    $action    = New-ScheduledTaskAction -Execute $workerExe -Argument $workerArg -WorkingDirectory $root
    $trigger   = New-ScheduledTaskTrigger -AtLogOn
    $principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited
    $settings  = New-ScheduledTaskSettingsSet -ExecutionTimeLimit 0 -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)

    Unregister-ScheduledTask -TaskName $taskName -Confirm:$false -ErrorAction SilentlyContinue
    Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Force | Out-Null
    Start-ScheduledTask -TaskName $taskName
    Write-Ok "Task Scheduler task '$taskName' registered and started."
}

# ---------------------------------------------------------------------------
# Step 12: Register Streamlit as a startup task
# ---------------------------------------------------------------------------

function Install-StreamlitStartup([string]$root) {
    Write-Step "Streamlit startup task"
    $taskName  = "UmbertoStreamlit"
    $exe       = "`"$root\.venv\Scripts\python.exe`""
    $arg       = "-m streamlit run `"$root\src\gui\streamlit_app.py`" --server.port 8501 --server.address 127.0.0.1"
    $action    = New-ScheduledTaskAction -Execute $exe -Argument $arg -WorkingDirectory $root
    $trigger   = New-ScheduledTaskTrigger -AtLogOn
    $principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited
    $settings  = New-ScheduledTaskSettingsSet -ExecutionTimeLimit 0

    Unregister-ScheduledTask -TaskName $taskName -Confirm:$false -ErrorAction SilentlyContinue
    Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Force | Out-Null
    Start-ScheduledTask -TaskName $taskName
    Write-Ok "Streamlit startup task registered and started."
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

try {
    Assert-Admin
    Assert-Winget
    Ensure-Git
    Ensure-Python

    $PROJECT_ROOT = Get-ProjectRoot

    Ensure-Venv     $PROJECT_ROOT
    Ensure-WSL2
    Ensure-DockerDesktop
    Wait-ForDocker
    Ensure-QdrantContainer
    Ensure-DataDir  $PROJECT_ROOT
    Install-Worker  $PROJECT_ROOT
    Install-StreamlitStartup $PROJECT_ROOT

    Write-Host ""
    Write-Host "========================================" -ForegroundColor Green
    Write-Host " Umberto installed successfully!" -ForegroundColor Green
    Write-Host "========================================" -ForegroundColor Green
    Write-Host ""
    Write-Host " Web UI : http://localhost:8501"
    Write-Host " Worker : check via   Get-Service UmbertoIndexer"
    Write-Host "          or          Get-ScheduledTask UmbertoIndexerWorker"
    Write-Host ""
    Write-Host " Opening browser in 5 seconds..."
    Start-Sleep -Seconds 5
    Start-Process "http://localhost:8501"

} catch {
    Write-Host ""
    Write-Fail "Installation failed: $_"
    Write-Host $_.ScriptStackTrace -ForegroundColor DarkGray
    exit 1
}
