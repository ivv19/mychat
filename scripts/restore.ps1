# One-shot PostgreSQL restore for the compose deployment.
# Dry-run by default: prints the exact restore plan and exits. Pass -Apply
# to restore after confirming the target database and stopping the API.
# Uses pg_restore --clean --if-exists --no-owner and never deletes volumes.
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateScript({ Test-Path -LiteralPath $_ -PathType Leaf })]
    [string]$BackupPath,

    [string]$Database = "mychat",
    [string]$User = "mychat",
    [string]$ComposeFile = "compose.yaml",
    [switch]$Apply
)

$ErrorActionPreference = "Stop"

function Resolve-AbsolutePath {
    param([string]$Path)
    if ([System.IO.Path]::IsPathRooted($Path)) {
        return [System.IO.Path]::GetFullPath($Path)
    }
    return [System.IO.Path]::GetFullPath((Join-Path (Get-Location) $Path))
}

$resolvedBackup = Resolve-AbsolutePath $BackupPath
if (-not (Test-Path -LiteralPath $resolvedBackup -PathType Leaf)) {
    throw "Backup file not found: $resolvedBackup"
}
if ((Get-Item -LiteralPath $resolvedBackup).Length -eq 0) {
    throw "Backup file is empty: $resolvedBackup"
}

if (-not $Apply) {
    Write-Host "DRY-RUN: no changes were made. Pass -Apply to restore."
    Write-Host "Planned steps:"
    Write-Host "  1. docker compose cp <backup> postgres:/backups/<file>"
    Write-Host "  2. pg_restore --clean --if-exists --no-owner -U $User -d $Database /backups/<file>"
    Write-Host "  3. docker compose run --rm migrate (apply migration head)"
    exit 0
}

Write-Host "Target database: $Database (service: postgres, user: $User)."
$confirmation = Read-Host "Type the database name to confirm"
if ($confirmation -ne $Database) {
    throw "Target database confirmation failed; restore aborted."
}

# Offline API confirmation: refuse while the API reports ready.
try {
    $ready = Invoke-RestMethod -Uri "http://127.0.0.1:8000/health/ready" -TimeoutSec 3
    if ($ready.status -eq "ready") {
        throw "API is ready; stop it first with: docker compose stop api"
    }
}
catch {
    if ($_.Exception.Message -like "*API is ready*") {
        throw
    }
}

$repoRoot = Split-Path -Parent $PSScriptRoot
$backupMount = Join-Path $repoRoot "backups"
if (-not (Test-Path -LiteralPath $backupMount -PathType Container)) {
    throw "Missing backups mount: $backupMount (run docker compose up -d postgres first)"
}

$fileName = Split-Path -Leaf $resolvedBackup
$containerPath = "/backups/$fileName"

Push-Location $repoRoot
try {
    docker compose cp $resolvedBackup postgres:$containerPath
    if ($LASTEXITCODE -ne 0) {
        throw "docker compose cp failed with exit code $LASTEXITCODE"
    }
    docker compose -f $ComposeFile exec -T postgres pg_restore --clean --if-exists --no-owner -U $User -d $Database $containerPath
    if ($LASTEXITCODE -ne 0) {
        throw "pg_restore failed with exit code $LASTEXITCODE"
    }
    docker compose -f $ComposeFile run --rm migrate
    if ($LASTEXITCODE -ne 0) {
        throw "Post-restore migration failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}

Write-Host "Restore complete. Start the API: docker compose up -d api"
Write-Host "Verify: Invoke-RestMethod http://127.0.0.1:8000/health/ready"
