param(
    [string]$AdbPath = 'adb.exe',
    [string]$Serial,
    [ValidateSet('auto','data','temporary')][string]$Storage = 'auto',
    [string]$ModelPath,
    [string]$VadPath,
    [string]$CacheDirectory = (Join-Path $PSScriptRoot 'model-cache')
)
$ErrorActionPreference = 'Stop'
$adb = (Get-Command -Name $AdbPath -CommandType Application -ErrorAction Stop).Source
$parameters = @{ CacheDirectory = $CacheDirectory }
if ($ModelPath) { $parameters.ModelPath = $ModelPath }
if ($VadPath) { $parameters.VadPath = $VadPath }
$assets = & (Join-Path $PSScriptRoot 'Get-Models.ps1') @parameters
$arguments = @('--adb',$adb,'--storage',$Storage,'--model',$assets.Model,'--vad',$assets.Vad)
if ($Serial) { $arguments += @('--serial',$Serial) }
python (Join-Path $PSScriptRoot 'tools/install-models.py') @arguments
if ($LASTEXITCODE -ne 0) { throw 'TinyASR model installation failed.' }
