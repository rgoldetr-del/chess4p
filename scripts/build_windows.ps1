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

$makensisPath = (Get-Command makensis.exe -ErrorAction SilentlyContinue).Source
if (-not $makensisPath) {
    $makensisPath = (Get-Command makensis -ErrorAction SilentlyContinue).Source
}
if ($makensisPath -and -not (Test-Path -LiteralPath $makensisPath)) {
    $makensisPath = $null
}
if (-not $makensisPath) {
    $nsisCandidates = @(
        (Join-Path ${env:ProgramFiles(x86)} "NSIS\makensis.exe"),
        (Join-Path $env:ProgramFiles "NSIS\makensis.exe")
    )
    $nsisCandidates = $nsisCandidates | Where-Object { $_ -and (Test-Path -LiteralPath $_) }

    if (-not $nsisCandidates -and $env:ChocolateyInstall) {
        $chocoNsisDir = Join-Path $env:ChocolateyInstall "lib\nsis"
        if (Test-Path -LiteralPath $chocoNsisDir) {
            $nsisCandidates = Get-ChildItem -LiteralPath $chocoNsisDir -Filter makensis.exe -File -Recurse -ErrorAction SilentlyContinue |
                Select-Object -First 1 -ExpandProperty FullName
        }
    }

    if ($nsisCandidates) {
        $makensisPath = $nsisCandidates | Select-Object -First 1
    }
}
if (-not $makensisPath) {
    throw "Не найден makensis.exe. Установите NSIS и добавьте его в PATH."
}
Write-Host "Используется NSIS: $makensisPath"

$nsisScript = Join-Path $repo "installer\chess4p.nsi"
$nsisArgs = @(
    "-DOUTFILE=`"$installer`"",
    "-DSTAGE_DIR=`"$stage`"",
    "-DINSTALLER_ICON=`"$($repo)\gui\assets\chess4p.ico`"",
    "`"$nsisScript`""
)
$nsisProcess = Start-Process -FilePath $makensisPath -ArgumentList $nsisArgs -NoNewWindow -Wait -PassThru
if ($nsisProcess.ExitCode -ne 0) {
    throw "NSIS завершился с кодом $($nsisProcess.ExitCode)"
}

if (-not (Test-Path $installer)) {
    throw "NSIS не создал установщик: $installer"
}

Write-Host "Установщик готов: $installer"
