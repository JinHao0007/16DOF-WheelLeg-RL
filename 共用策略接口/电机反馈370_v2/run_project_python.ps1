param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$PythonArguments
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\environment.ps1"
$unifiedPython = Join-Path $unifiedRuntimeRoot '.venv\Scripts\python.exe'
if ($env:UNIFIED_PYTHON) { $unifiedPython = $env:UNIFIED_PYTHON }
if (-not (Test-Path -LiteralPath $unifiedPython -PathType Leaf)) {
    throw '找不到 Python 环境。先运行 .\setup_env.ps1，或设置 UNIFIED_PYTHON 为已有兼容环境的 python.exe 绝对路径。'
}
& $unifiedPython @PythonArguments
if ($LASTEXITCODE -ne 0) { throw "Python exited with code $LASTEXITCODE" }
