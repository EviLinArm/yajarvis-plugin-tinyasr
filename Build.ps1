param([string]$SdkArchive, [string]$SdkArchiveSha256, [string]$ZigDirectory)
$ErrorActionPreference = 'Stop'
if ([bool]$SdkArchive -ne [bool]$SdkArchiveSha256) {
    throw 'Specify both -SdkArchive and -SdkArchiveSha256 for an offline SDK export.'
}
if ($SdkArchive) { $SdkArchive = (Get-Item -LiteralPath $SdkArchive).FullName }
if ($ZigDirectory) { $ZigDirectory = (Get-Item -LiteralPath $ZigDirectory).FullName }
$oldPath = $env:Path
$oldFlags = $env:CARGO_ENCODED_RUSTFLAGS
$oldLto = $env:CARGO_PROFILE_RELEASE_LTO
$cargoDirectory = if ($env:CARGO_HOME) {
    $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($env:CARGO_HOME)
} else {
    Join-Path $env:USERPROFILE '.cargo'
}
$sourcePaths = @(
    @{ Local = $env:USERPROFILE; Public = '/build/user' }
    @{ Local = $cargoDirectory; Public = '/build/cargo' }
    @{ Local = $PSScriptRoot; Public = '/src/tinyasr-classic' }
)
$compilerFlags = foreach ($source in $sourcePaths) {
    foreach ($prefix in (@($source.Local, $source.Local.Replace('\', '/')) | Select-Object -Unique)) {
        "--remap-path-prefix=$prefix=$($source.Public)"
    }
}
Push-Location $PSScriptRoot
try {
    $sdkArgs = @()
    if ($SdkArchive) { $sdkArgs = @('--archive', $SdkArchive, '--sha256', $SdkArchiveSha256) }
    python tools/prepare-sdk.py @sdkArgs
    if ($LASTEXITCODE) { throw 'SDK verification failed' }
    $env:CARGO_ENCODED_RUSTFLAGS = $compilerFlags -join [char]31
    cargo build --locked --release
    if ($LASTEXITCODE) { throw 'Windows build failed' }
    if ($ZigDirectory) { $env:Path = (Get-Item -LiteralPath $ZigDirectory).FullName + ';' + $env:Path }
    $armFlags = $compilerFlags + @('-C', 'target-cpu=generic', '-C', 'target-feature=+crt-static')
    $env:CARGO_ENCODED_RUSTFLAGS = $armFlags -join [char]31
    # Keep ARM64 decoding inside the Classic Streaming finalization budget.
    $env:CARGO_PROFILE_RELEASE_LTO = 'fat'
    cargo zigbuild --locked --release --target aarch64-unknown-linux-musl
    if ($LASTEXITCODE) { throw 'ARM build failed' }
    $elf = 'target/aarch64-unknown-linux-musl/release/tinyasr-classic'
    New-Item -ItemType Directory -Force dist | Out-Null
    $verification = python tools/verify-elf.py $elf
    if ($LASTEXITCODE) { throw 'ELF verification failed' }
    [IO.File]::WriteAllLines((Join-Path $PSScriptRoot 'dist/elf.json'), [string[]]$verification)
    python -c "import sys,zipfile; z=zipfile.ZipFile('dist/tinyasr-classic-arm64.zip','w',zipfile.ZIP_DEFLATED); z.write('plugin.json'); z.write(sys.argv[1],'tinyasr-classic'); z.close()" $elf
    if ($LASTEXITCODE) { throw 'Plugin ZIP creation failed' }
    # YaJarvis discovers ARM64 plugins by the exact release asset name.
    Copy-Item -LiteralPath dist/tinyasr-classic-arm64.zip -Destination dist/jarvis-plugin-arm64.zip -Force
    Get-FileHash -LiteralPath dist/jarvis-plugin-arm64.zip, dist/tinyasr-classic-arm64.zip
} finally {
    $env:Path = $oldPath
    $env:CARGO_ENCODED_RUSTFLAGS = $oldFlags
    $env:CARGO_PROFILE_RELEASE_LTO = $oldLto
    Pop-Location
}
