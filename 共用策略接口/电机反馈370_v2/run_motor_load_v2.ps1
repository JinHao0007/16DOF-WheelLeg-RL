param([Parameter(ValueFromRemainingArguments=$true)][string[]]$TaskArguments)
$ErrorActionPreference='Stop'
$pythonArgs=@('-B',"$PSScriptRoot\tools\motor_load_v2.py")+$TaskArguments
& "$PSScriptRoot\run_project_python.ps1" -PythonArguments $pythonArgs
if($LASTEXITCODE -ne 0){throw "Motor-load v2 check failed:$LASTEXITCODE"}