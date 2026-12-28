param(
    [string]$ModelPath,
    [string]$VadPath,
    [string]$CacheDirectory = (Join-Path $PSScriptRoot 'model-cache')
)
$ErrorActionPreference = 'Stop'
$manifest = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'model-manifest.json') -Raw | ConvertFrom-Json
$cache = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($CacheDirectory)
New-Item -ItemType Directory -Force $cache | Out-Null

function Test-Asset {
    param([string]$Path, [long]$Length, [string]$Hash)
    (Test-Path -LiteralPath $Path -PathType Leaf) -and
        ((Get-Item -LiteralPath $Path).Length -eq $Length) -and
        ((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -eq $Hash)
}

function Expand-ProbeAsset {
    param([string]$Archive, [string]$Target, [long]$ExpectedLength)
    $inputStream = [IO.File]::OpenRead($Archive)
    try {
        $gzip = New-Object IO.Compression.GzipStream($inputStream, [IO.Compression.CompressionMode]::Decompress)
        try {
            $output = [IO.File]::Open($Target, [IO.FileMode]::CreateNew)
            try {
                $buffer = New-Object byte[] 65536
                while (($n = $gzip.Read($buffer,0,$buffer.Length)) -gt 0) {
                    if ($output.Length + $n -gt $ExpectedLength) { throw 'Expanded asset exceeds manifest length' }
                    $output.Write($buffer,0,$n)
                }
            } finally { $output.Dispose() }
        } finally { $gzip.Dispose() }
    } finally { $inputStream.Dispose() }
}

$paths = @{}
foreach ($asset in $manifest.assets) {
    $custom = if ($asset.file -eq 'en-ru-uk.tzf') { $ModelPath } else { $VadPath }
    if (!$custom -and $ModelPath -and $asset.file -eq 'silero_vad.onnx') {
        $modelDirectory = Split-Path -Parent ($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($ModelPath))
        foreach ($name in @($asset.file, "$($asset.file).gz")) {
            $candidate = Join-Path $modelDirectory $name
            if (Test-Path -LiteralPath $candidate -PathType Leaf) { $custom = $candidate; break }
        }
        if (!$custom) { throw 'Offline mode needs silero_vad.onnx beside -ModelPath, or -VadPath.' }
    }
    if ($custom) {
        $custom = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($custom)
        if (Test-Asset $custom $asset.bytes $asset.sha256) {
            $paths[$asset.file] = $custom
            continue
        }
        if (!(Test-Asset $custom $asset.gzip_bytes $asset.gzip_sha256)) {
            throw "Model asset hash or size mismatch ($($asset.file))"
        }
    }
    $raw = Join-Path $cache $asset.file
    if (!(Test-Asset $raw $asset.bytes $asset.sha256)) {
        $temporary = "$raw.$([Guid]::NewGuid().ToString('N')).partial"
        $archive = "$temporary.gz"
        try {
            $source = $custom
            if (!$source) {
                Invoke-WebRequest -UseBasicParsing -Uri ($asset.url + '?download=true') -TimeoutSec 180 -OutFile $archive
                if (!(Test-Asset $archive $asset.gzip_bytes $asset.gzip_sha256)) {
                    throw "Downloaded asset hash or size mismatch ($($asset.file))"
                }
                $source = $archive
            }
            Expand-ProbeAsset $source $temporary $asset.bytes
            if (!(Test-Asset $temporary $asset.bytes $asset.sha256)) {
                throw "Expanded asset hash or size mismatch ($($asset.file))"
            }
            # A concurrent preparation can only publish the same verified content.
            Move-Item -LiteralPath $temporary -Destination $raw -Force
        } finally {
            Remove-Item -LiteralPath $temporary,$archive -Force -ErrorAction SilentlyContinue
        }
    }
    $paths[$asset.file] = $raw
}
[pscustomobject]@{ Model = $paths['en-ru-uk.tzf']; Vad = $paths['silero_vad.onnx'] }
