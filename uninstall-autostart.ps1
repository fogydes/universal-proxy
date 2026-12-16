<#
    uninstall-autostart.ps1 -- remove the Windows logon scheduled task and stop UniversalProxy.
#>

[CmdletBinding()]
param(
    [string]$TaskName = 'UniversalProxy',
    [int]$Port = 8788
)

$ErrorActionPreference = 'Stop'

$existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($existing) {
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "[ ok  ] Removed scheduled task '$TaskName'." -ForegroundColor Green
} else {
    Write-Host "[info ] Scheduled task '$TaskName' was not registered." -ForegroundColor Gray
}

$pids = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
    Select-Object -ExpandProperty OwningProcess -Unique
foreach ($procId in $pids) {
    try {
        $p = Get-CimInstance Win32_Process -Filter "ProcessId=$procId" -ErrorAction SilentlyContinue
        if ($p -and $p.CommandLine -match 'service\.py|uvicorn proxy:app') {
            Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
            Write-Host "[ ok  ] Stopped proxy process PID $procId on port $Port." -ForegroundColor Green
        }
    } catch { }
}
