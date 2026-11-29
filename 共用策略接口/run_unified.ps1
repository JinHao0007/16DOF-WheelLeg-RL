param([Parameter(ValueFromRemainingArguments=$true)][string[]]$TaskArguments)
$ErrorActionPreference='Stop'
$env:PYTHONUNBUFFERED='1'
$env:PYTHONUTF8='1'
$env:PYTHONNOUSERSITE='1'
$env:TORCH_HOME=Join-Path $PSScriptRoot '.cache\torch'
$env:TORCH_EXTENSIONS_DIR=Join-Path $PSScriptRoot '.cache\torch_extensions'
$env:XDG_CACHE_HOME=Join-Path $PSScriptRoot '.cache\xdg'
& "$PSScriptRoot\run_project_python.ps1" -B "$PSScriptRoot\tools\validate_unified.py" @TaskArguments
if ($LASTEXITCODE -ne 0) { throw "Unified validation failed: $LASTEXITCODE" }
