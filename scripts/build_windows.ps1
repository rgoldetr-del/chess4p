param(
    [string]$OutDir = "dist",
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

$stage = Join-Path $repo "dist\chess4p"
$outDir = Join-Path $repo $OutDir
$installer = Join-Path $outDir "Chess4P-Setup.exe"

New-Item -ItemType Directory -Force $outDir | Out-Null
if (Test-Path $stage) {
    Remove-Item $stage -Recurse -Force
}
New-Item -ItemType Directory -Force $stage | Out-Null

if (-not $SkipBuild) {
    cargo build --release --package chess4p-gui
}

$exe = Join-Path $repo "target\release\chess4p-gui.exe"
if (-not (Test-Path $exe)) {
    throw "Не найден собранный exe: $exe"
}

Copy-Item $exe $stage
Copy-Item (Join-Path $repo "gui\assets") $stage -Recurse -Force
Copy-Item (Join-Path $repo "bot") $stage -Recurse -Force
Copy-Item (Join-Path $repo "scripts") $stage -Recurse -Force
Copy-Item (Join-Path $repo "README.md") $stage

$runtime = Join-Path $repo "gui\ort_runtime"
if (Test-Path $runtime) {
    Copy-Item $runtime $stage -Recurse -Force
}

foreach ($model in @("gui\model.onnx", "gui\model.onnx.data", "model.onnx", "model.onnx.data")) {
    $path = Join-Path $repo $model
    if (Test-Path $path) {
        Copy-Item $path $stage -Force
    }
}

$makensis = Get-Command makensis.exe -ErrorAction SilentlyContinue
if (-not $makensis) {
    $makensis = Get-Command makensis -ErrorAction SilentlyContinue
}
if (-not $makensis) {
    Write-Host "Сборка staged-папки готова: $stage"
    Write-Host "Для создания EXE установите NSIS (makensis) и запустите:"
    Write-Host "  makensis -DOUTFILE=$installer -DSTAGE_DIR=$stage -DINSTALLER_ICON=$repo\gui\assets\chess4p.ico installer\chess4p.nsi"
    exit 0
}

& $makensis.Source `
    "-DOUTFILE=$installer" `
    "-DSTAGE_DIR=$stage" `
    "-DINSTALLER_ICON=$($repo)\gui\assets\chess4p.ico" `
    (Join-Path $repo "installer\chess4p.nsi")

if (-not (Test-Path $installer)) {
    throw "NSIS не создал установщик: $installer"
}

Write-Host "Установщик готов: $installer"
