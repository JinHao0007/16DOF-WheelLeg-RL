param([Parameter(ValueFromRemainingArguments = $true)][string[]]$PythonArguments)
$ErrorActionPreference = 'Stop'
$workspace = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$runtime = Join-Path $workspace '16DOF-WheelLeg-RL'
$cache = Join-Path $PSScriptRoot '.cache'
foreach ($item in @{
    TMP='tmp'; TEMP='tmp'; TMPDIR='tmp'; WARP_CACHE_PATH='warp'; CUDA_CACHE_PATH='cuda';
    MPLCONFIGDIR='mpl'; TORCHINDUCTOR_CACHE_DIR='torchinductor'; TRITON_CACHE_DIR='triton';
    TORCH_HOME='torch'; TORCH_EXTENSIONS_DIR='torch_extensions'; XDG_CACHE_HOME='xdg'; UV_CACHE_DIR='uv'
}.GetEnumerator()) {
    Set-Item "Env:$($item.Key)" (Join-Path $cache $item.Value)
}
New-Item -ItemType Directory -Force -Path $env:TMP | Out-Null
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = (Join-Path $workspace 'URDF-DOG') + [IO.Path]::PathSeparator + (Join-Path $runtime 'src')
Push-Location $PSScriptRoot
try {
    & (Join-Path $runtime '.venv\Scripts\python.exe') -B -u @PythonArguments
    if ($LASTEXITCODE -ne 0) { throw "Transfer run exited with code $LASTEXITCODE" }
} finally {
    Pop-Location
}
