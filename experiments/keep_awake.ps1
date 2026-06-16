# Keep system awake while experiment Python jobs run (prevents sleep/hibernate).
Add-Type @"
using System;
using System.Runtime.InteropServices;
public static class ExecutionState {
    [DllImport("kernel32.dll", CharSet = CharSet.Auto, SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint esFlags);
}
"@

$ES_CONTINUOUS = [uint32]0x80000000
$ES_SYSTEM_REQUIRED = [uint32]0x00000001
$ES_DISPLAY_REQUIRED = [uint32]0x00000002

$log = "D:\acrptc-pinn\outputs\keep_awake.log"
function Log($msg) {
    $line = "[$(Get-Date -Format o)] $msg"
    Add-Content -Path $log -Value $line
}

Log "keep_awake started (display+system required)"
while ($true) {
    $procs = Get-Process python -ErrorAction SilentlyContinue
    if ($procs) {
        [void][ExecutionState]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED -bor $ES_DISPLAY_REQUIRED)
        Start-Sleep -Seconds 30
    } else {
        [void][ExecutionState]::SetThreadExecutionState($ES_CONTINUOUS)
        Log "no python processes — keep_awake exiting"
        break
    }
}
