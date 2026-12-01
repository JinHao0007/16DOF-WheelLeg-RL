$ErrorActionPreference = 'Stop'
$unifiedRoot = $PSScriptRoot
if ([IO.Path]::GetPathRoot($unifiedRoot) -eq 'C:\') {
    throw '请把整个共用策略接口目录放在非 C 盘后运行。'
}
# NVRTC on Windows does not accept Unicode PCH/cache/include paths.
# Keep code in the requested Chinese folder, but use an ASCII project ancestor
# for disposable runtime files and the optional dedicated virtual environment.
$unifiedRuntimeRoot = $unifiedRoot
if ($unifiedRuntimeRoot -match '[^\x00-\x7F]') {
    $asciiAncestor = Split-Path -Parent $unifiedRoot
    while ($asciiAncestor -and $asciiAncestor -match '[^\x00-\x7F]') {
        $asciiAncestor = Split-Path -Parent $asciiAncestor
    }
    if (-not $asciiAncestor -or $asciiAncestor -eq [IO.Path]::GetPathRoot($asciiAncestor)) {
        throw 'CUDA需要项目内英文运行路径。请把仓库放在非C盘英文路径，例如 F:\code\wheelleg，再进入共用策略接口运行。'
    }
    $sha = [Security.Cryptography.SHA256]::Create()
    try { $runtimeId = [BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($unifiedRoot))).Replace('-', '').Substring(0, 12).ToLowerInvariant() }
    finally { $sha.Dispose() }
    $unifiedRuntimeRoot = Join-Path $asciiAncestor ".cache\unified-runtime\$runtimeId"
}
$env:PYTHONPATH = "$unifiedRoot\src;$unifiedRoot\vendor\mjlab\src;$unifiedRoot"
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONUNBUFFERED = '1'
foreach ($cacheEntry in @{
    TMP='tmp'; TEMP='tmp'; TMPDIR='tmp'; UV_CACHE_DIR='uv'; PIP_CACHE_DIR='pip';
    WARP_CACHE_PATH='warp'; CUDA_CACHE_PATH='cuda'; MPLCONFIGDIR='mpl';
    TORCHINDUCTOR_CACHE_DIR='torchinductor'; TRITON_CACHE_DIR='triton';
    TORCH_HOME='torch'; TORCH_EXTENSIONS_DIR='torch_extensions'; XDG_CACHE_HOME='xdg'
}.GetEnumerator()) {
    $cachePath = Join-Path $unifiedRuntimeRoot ('.cache\' + $cacheEntry.Value)
    New-Item -ItemType Directory -Force -Path $cachePath | Out-Null
    Set-Item "Env:$($cacheEntry.Key)" $cachePath
}
Set-Location -LiteralPath $unifiedRoot
