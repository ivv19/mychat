# Generates assets/mychat.ico (Claude-style starburst) for the desktop shortcut.
# Usage: .\scripts\make-icon.ps1
[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Drawing

$root = Split-Path -Parent $PSScriptRoot
$assets = Join-Path $root "assets"
New-Item -ItemType Directory -Force -Path $assets | Out-Null
$icoPath = Join-Path $assets "mychat.ico"
$pngPath = Join-Path $assets "mychat.png"

$size = 256
$bmp = New-Object System.Drawing.Bitmap($size, $size)
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
$g.Clear([System.Drawing.Color]::Transparent)

# Rounded-rect background clip (rx=56 at 256px, mirror of icon.svg rx=28 at 128px).
$radius = [float]56
$d = 2 * $radius
$bgPath = New-Object System.Drawing.Drawing2D.GraphicsPath
$bgPath.AddArc(0, 0, $d, $d, 180, 90)
$bgPath.AddArc($size - $d, 0, $d, $d, 270, 90)
$bgPath.AddArc($size - $d, $size - $d, $d, $d, 0, 90)
$bgPath.AddArc(0, $size - $d, $d, $d, 90, 90)
$bgPath.CloseFigure()
$g.SetClip($bgPath)

$bgRect = New-Object System.Drawing.Rectangle(0, 0, $size, $size)
$bgBrush = New-Object System.Drawing.Drawing2D.LinearGradientBrush(
    $bgRect,
    [System.Drawing.Color]::FromArgb(255, 250, 247, 240),
    [System.Drawing.Color]::FromArgb(255, 239, 230, 216),
    90.0)
$g.FillRectangle($bgBrush, $bgRect)
$g.ResetClip()

# Starburst: the same four bezier segments as icon.svg, scaled x2.
$star = New-Object System.Drawing.Drawing2D.GraphicsPath
$star.AddBezier(128, 44, 134, 94, 162, 122, 212, 128)
$star.AddBezier(212, 128, 162, 134, 134, 162, 128, 212)
$star.AddBezier(128, 212, 94, 162, 122, 134, 44, 128)
$star.AddBezier(44, 128, 94, 122, 122, 94, 128, 44)
$star.CloseFigure()

$starRect = New-Object System.Drawing.Rectangle(0, 0, $size, $size)
$starBrush = New-Object System.Drawing.Drawing2D.LinearGradientBrush(
    $starRect,
    [System.Drawing.Color]::FromArgb(255, 217, 119, 87),
    [System.Drawing.Color]::FromArgb(255, 192, 90, 53),
    45.0)
$g.FillPath($starBrush, $star)

$borderPen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(255, 227, 220, 205), 4)
$g.DrawPath($borderPen, $bgPath)

$bmp.Save($pngPath, [System.Drawing.Imaging.ImageFormat]::Png)

$icon = [System.Drawing.Icon]::FromHandle($bmp.GetHicon())
$stream = [System.IO.File]::Create($icoPath)
try {
    $icon.Save($stream)
}
finally {
    $stream.Close()
    $g.Dispose()
    $bmp.Dispose()
    $icon.Dispose()
}

Write-Host "Icon written: $icoPath"
Write-Host "PNG preview: $pngPath"