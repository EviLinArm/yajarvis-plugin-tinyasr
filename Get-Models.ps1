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

function Receive-ModelAsset {
    param([Uri]$Uri, [string]$Target, [long]$ExpectedLength)
    $deadline = [Diagnostics.Stopwatch]::StartNew()
    for ($redirect = 0; $redirect -le 4; $redirect++) {
        if ($Uri.Scheme -ne 'https' -or $Uri.UserInfo -or !$Uri.IsDefaultPort -or
            ($Uri.Host -ne 'huggingface.co' -and !$Uri.Host.EndsWith('.hf.co'))) {
            throw 'Model download uses an unapproved host or transport.'
        }
        $request = [Net.HttpWebRequest]::Create($Uri)
        $request.AllowAutoRedirect = $false
        $request.Timeout = 15000
        $request.ReadWriteTimeout = 15000
        try { $response = $request.GetResponse() }
        catch { throw 'Model download failed. Check network access and retry.' }
        try {
            if ([int]$response.StatusCode -in 301,302,303,307,308) {
                if (!$response.Headers['Location']) { throw 'Model download redirect has no destination.' }
                $Uri = [Uri]::new($Uri, $response.Headers['Location'])
                continue
            }
            if ([int]$response.StatusCode -ne 200 -or
                ($response.ContentLength -ge 0 -and $response.ContentLength -ne $ExpectedLength)) {
                throw 'Unexpected model response status or length.'
            }
            $inputStream = $response.GetResponseStream()
            try {
                $output = [IO.File]::Open($Target, [IO.FileMode]::CreateNew)
                try {
                    $buffer = New-Object byte[] 65536
                    while (($read = $inputStream.Read($buffer, 0, $buffer.Length)) -gt 0) {
                        if ($deadline.Elapsed.TotalSeconds -gt 180 -or $output.Length + $read -gt $ExpectedLength) {
                            throw 'Model download exceeds the time or size limit.'
                        }
                        $output.Write($buffer, 0, $read)
                    }
                    if ($output.Length -ne $ExpectedLength) { throw 'Model download is incomplete.' }
                } finally { $output.Dispose() }
            } finally { $inputStream.Dispose() }
            return
        } finally { $response.Dispose() }
    }
    throw 'Too many model download redirects.'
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
                Receive-ModelAsset -Uri ($asset.url + '?download=true') -Target $archive -ExpectedLength $asset.gzip_bytes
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
