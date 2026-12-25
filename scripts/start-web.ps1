# One-click local launcher for the MyChat web app (SQLite mode).
# Usage:            .\scripts\start-web.ps1      start (or reuse) + open browser
#                   .\scripts\start-web.ps1 -Lan  bind to LAN (phone on same WiFi)
#                   .\scripts\start-web.ps1 -Stop stop the background server
[CmdletBinding()]
param(
    [switch]$Stop,
    [switch]$NoOpen,
    [switch]$Lan
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$url = "http://127.0.0.1:8000"
$python = Join-Path $root ".venv\Scripts\python.exe"
$outLog = Join-Path $root "uvicorn.out.log"
$errLog = Join-Path $root "uvicorn.err.log"

function Test-ServerUp {
    try {
        $null = Invoke-RestMethod -Uri "$url/health/live" -TimeoutSec 2
        return $true
    }
    catch {
        return $false
    }
}

if ($Stop) {
    $matches = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -like "*uvicorn*mychat.app:create_app*" }
    if ($matches) {
        foreach ($item in $matches) {
            Stop-Process -Id $item.ProcessId -Force -ErrorAction SilentlyContinue
        }
        Write-Host "Stopped the MyChat server."
    }
    else {
        Write-Host "No MyChat server is running."
    }
    exit 0
}

if (Test-ServerUp) {
    Write-Host "MyChat is already running: $url"
    if (-not $NoOpen) { Start-Process $url }
    exit 0
}

if (-not (Test-Path -LiteralPath $python)) {
    Write-Host "Virtual environment not found: $python"
    Write-Host "Create it first:  python -m venv .venv"
    exit 1
}

# Load the local .env file (if any) into this process so the server inherits
# keys such as MYCHAT_DEEPSEEK_API_KEY without printing them. Explicitly set
# environment variables always win over .env values.
$envFile = Join-Path $root ".env"
if (Test-Path -LiteralPath $envFile) {
    foreach ($line in Get-Content -LiteralPath $envFile) {
        $trimmed = $line.Trim()
        if ($trimmed -eq "" -or $trimmed.StartsWith("#")) { continue }
        $equals = $trimmed.IndexOf("=")
        if ($equals -le 0) { continue }
        $key = $trimmed.Substring(0, $equals).Trim()
        $value = $trimmed.Substring($equals + 1).Trim().Trim('"')
        if ($key -match "^[A-Za-z_][A-Za-z0-9_]*$" -and -not (Test-Path "Env:$key")) {
            Set-Item -Path "Env:$key" -Value $value
        }
    }
}

$env:MYCHAT_DATABASE_URL = "sqlite+aiosqlite:///./mychat_local.db"
$env:PYTHONPATH = Join-Path $root "src"

# Default binds to localhost only; -Lan exposes it to devices on the same WiFi.
$hostAddr = if ($Lan) { "0.0.0.0" } else { "127.0.0.1" }

$proc = Start-Process -FilePath $python `
    -ArgumentList "-m", "uvicorn", "mychat.app:create_app", "--factory", "--host", $hostAddr, "--port", "8000" `
    -WorkingDirectory $root `
    -WindowStyle Hidden `
    -RedirectStandardOutput $outLog `
    -RedirectStandardError $errLog `
    -PassThru

for ($i = 0; $i -lt 25; $i++) {
    Start-Sleep -Seconds 1
    if (Test-ServerUp) {
        Write-Host "MyChat started (PID $($proc.Id)): $url"
        if (-not $NoOpen) { Start-Process $url }
        exit 0
    }
}

Write-Host "Startup check timed out. See log: $errLog"
Add-Type -AssemblyName System.Windows.Forms
[System.Windows.Forms.MessageBox]::Show(
    "MyChat 启动超时（25 秒）。`n请查看日志：$errLog",
    "MyChat 启动失败",
    [System.Windows.Forms.MessageBoxButtons]::OK,
    [System.Windows.Forms.MessageBoxIcon]::Error
) | Out-Null
exit 1
