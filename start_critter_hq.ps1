param(
    [int]$Port = 7860,
    [string]$HostAddr = '127.0.0.1',
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$python = Join-Path $env:USERPROFILE 'AppData\Local\Programs\Python\Python313\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw "Python 3.13 was not found at $python"
}
$env:PYTHONPATH = $PSScriptRoot
if (-not $NoBrowser) {
    Start-Job -ScriptBlock {
        param($u)
        Start-Sleep -Milliseconds 1200
        Start-Process $u
    } -ArgumentList "http://${HostAddr}:${Port}" | Out-Null
}
& $python -B -m critter_hq.server.app --host $HostAddr --port $Port
