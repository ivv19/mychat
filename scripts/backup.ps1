# One-shot PostgreSQL backup for the compose deployment.
# Writes a UTC-named pg_dump -Fc temporary file through the postgres
# container's /backups bind mount, then atomically renames it to the
# explicit destination. Old backups are never deleted and credentials are
# never printed. Requires the postgres service to be running.
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Destination,

    [string]$Database = "mychat",
    [string]$User = "mychat",
    [string]$ComposeFile = "compose.yaml"
)

$ErrorActionPreference = "Stop"

function Resolve-AbsolutePath {
    param([string]$Path)
    if ([System.IO.Path]::IsPathRooted($Path)) {
        return [System.IO.Path]::GetFullPath($Path)
    }
    return [System.IO.Path]::GetFullPath((Join-Path (Get-Location) $Path))
}

$resolvedDestination = Resolve-AbsolutePath $Destination
$destinationDirectory = Split-Path -Parent $resolvedDestination
if (-not $destinationDirectory) {
    throw "Destination must include a directory."
}
if (-not (Test-Path -LiteralPath $destinationDirectory -PathType Container)) {
    throw "Destination directory does not exist: $destinationDirectory"
}
if (Test-Path -LiteralPath $resolvedDestination) {
    throw "Destination already exists; choose a new file name: $resolvedDestination"
}

$repoRoot = Split-Path -Parent $PSScriptRoot
$backupMount = Join-Path $repoRoot "backups"
if (-not (Test-Path -LiteralPath $backupMount -PathType Container)) {
    New-Item -ItemType Directory -Path $backupMount | Out-Null
}

$stamp = (Get-Date).ToUniversalTime().ToString("yyyyMMdd-HHmmss")
$temporaryName = "mychat-backup-$stamp-$([guid]::NewGuid().ToString('N')).dump"
$containerPath = "/backups/$temporaryName"
$temporaryLocalPath = Join-Path $backupMount $temporaryName

Push-Location $repoRoot
try {
    docker compose -f $ComposeFile exec -T postgres pg_dump -U $User -d $Database -Fc --no-owner --file $containerPath
    if ($LASTEXITCODE -ne 0) {
        throw "pg_dump failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}

if (-not (Test-Path -LiteralPath $temporaryLocalPath -PathType Leaf)) {
    throw "Backup file was not written: $temporaryLocalPath"
}
if ((Get-Item -LiteralPath $temporaryLocalPath).Length -eq 0) {
    throw "Backup file is empty; refusing to keep it."
}

Move-Item -LiteralPath $temporaryLocalPath -Destination $resolvedDestination
Write-Host "Backup written to $resolvedDestination"
Write-Host "Recommended order: backup, then migrate, then verify /health/ready."
