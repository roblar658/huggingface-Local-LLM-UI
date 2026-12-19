# Byggescript for Hugging Face Local Assistant MSI-installasjonspakke (Gemma 4 & Hybrid CUDA/AVX2+F16C)
$ErrorActionPreference = "Stop"

$repoRoot = (Get-Item $PSScriptRoot).Parent.FullName
Set-Location $repoRoot

# Sørg for at cargo, dotnet og wix er tilgjengelige i PATH
$extraPaths = @(
    "$env:USERPROFILE\.cargo\bin",
    "$env:USERPROFILE\.dotnet\tools",
    "C:\Users\rober\scoop\apps\rust-gnu\1.99.1\bin",
    "C:\Users\rober\scoop\apps\rust-gnu\current\bin",
    "C:\Users\rober\scoop\shims"
)
foreach ($p in $extraPaths) {
    if ((Test-Path $p) -and ($env:PATH -notlike "*$p*")) {
        $env:PATH = "$p;$env:PATH"
    }
}

foreach ($tool in @("cargo", "dotnet", "wix")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "Fant ikke nødvendig verktøy '$tool' i PATH."
    }
}

# Lukk eventuelle kjørende instanser for å unngå fil-lås under kompilering og pakking
Stop-Process -Name "hf_local_assistant" -Force -ErrorAction SilentlyContinue
Stop-Process -Name "win_ocr" -Force -ErrorAction SilentlyContinue

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host " 1. Bygger optimalisert release-binær med cargo..." -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan
cargo build --release
if ($LASTEXITCODE -ne 0) {
    throw "cargo build --release feilet (exit code $LASTEXITCODE)"
}

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host " 2. Bygger Windows native OCR-hjelpeverktøy (win_ocr)..." -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan
$winOcrProj = Join-Path $repoRoot "tools\win_ocr\win_ocr.csproj"
$winOcrPub  = Join-Path $repoRoot "target\release\win_ocr_publish"
$winOcrOut  = Join-Path $repoRoot "target\release\win_ocr.exe"

dotnet publish $winOcrProj -c Release -r win-x64 --self-contained false `
    -p:PublishSingleFile=true -p:DebugType=None -p:DebugSymbols=false `
    -o $winOcrPub
if ($LASTEXITCODE -ne 0) {
    throw "dotnet publish for win_ocr feilet (exit code $LASTEXITCODE)"
}

$builtOcr = Join-Path $winOcrPub "win_ocr.exe"
if (-not (Test-Path $builtOcr)) {
    throw "Fant ikke bygget win_ocr.exe i $winOcrPub"
}
Copy-Item -Path $builtOcr -Destination $winOcrOut -Force
Remove-Item -Path $winOcrPub -Recurse -Force -ErrorAction SilentlyContinue

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host " 3. Pakker MSI med WiX Toolset v4..." -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan
Set-Location $PSScriptRoot

$msiFile = Join-Path $PSScriptRoot "HuggingFaceLocalAssistant.msi"
if (Test-Path $msiFile) {
    Remove-Item $msiFile -Force
}

wix build Package.wxs -ext WixToolset.UI.wixext -arch x64 -o HuggingFaceLocalAssistant.msi
if ($LASTEXITCODE -ne 0) {
    throw "wix build feilet (exit code $LASTEXITCODE)"
}

# Rydd bort evt. generert .wixpdb ved siden av MSI
Remove-Item (Join-Path $PSScriptRoot "HuggingFaceLocalAssistant.wixpdb") -Force -ErrorAction SilentlyContinue

if (Test-Path $msiFile) {
    $pkgVer = ([xml](Get-Content (Join-Path $PSScriptRoot "Package.wxs"))).Wix.Package.Version
    $item = Get-Item $msiFile
    $sizeMb = [math]::Round(($item.Length / 1MB), 2)
    $hash = (Get-FileHash $msiFile -Algorithm SHA256).Hash
    Write-Host "========================================================" -ForegroundColor Green
    Write-Host " MSI-installasjonsfil (v$pkgVer) er ferdig bygget!" -ForegroundColor Green
    Write-Host " Sti:       $msiFile" -ForegroundColor Yellow
    Write-Host " Størrelse: $sizeMb MB" -ForegroundColor Yellow
    Write-Host " SHA-256:   $hash" -ForegroundColor Yellow
    Write-Host "========================================================" -ForegroundColor Green
} else {
    throw "MSI-filen ble ikke opprettet: $msiFile"
}
