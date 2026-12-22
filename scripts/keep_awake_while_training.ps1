# Prevents idle sleep while SmartFarm training runs; exits (and restores normal sleep) when it finishes.
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
$ES_CONTINUOUS = [uint32]"0x80000000"; $ES_SYSTEM_REQUIRED = [uint32]"0x00000001"
[Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED) | Out-Null
while (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "train_all_vision|train_vision" }) { Start-Sleep -Seconds 60 }
[Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
