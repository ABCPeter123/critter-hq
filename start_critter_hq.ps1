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
# Prevent duplicate split-brain CritterHQ servers on Windows: cleanly replace any existing CritterHQ listener on $Port.
try {
    $existing = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique
    foreach ($epid in $existing) {
        if ($epid -and $epid -ne $PID) {
            $procInfo = Get-CimInstance Win32_Process -Filter "ProcessId=$epid" -ErrorAction SilentlyContinue
            if ($procInfo -and $procInfo.CommandLine -match 'critter_hq\.server\.app') {
                Write-Host "Stopping existing CritterHQ server on port $Port (PID $epid)..."
                Stop-Process -Id $epid -Force -ErrorAction SilentlyContinue
                Start-Sleep -Milliseconds 400
            }
        }
    }
} catch {}
if (-not $NoBrowser) {
    Start-Job -ScriptBlock {
        param($u)
        Start-Sleep -Milliseconds 1200
        Start-Process $u
    } -ArgumentList "http://${HostAddr}:${Port}" | Out-Null
}
& $python -B -m critter_hq.server.app --host $HostAddr --port $Port
