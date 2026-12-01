param([string]$Python = '')
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\environment.ps1"
$unifiedVenv = Join-Path $unifiedRuntimeRoot '.venv'
$unifiedPython = Join-Path $unifiedVenv 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $unifiedPython)) {
    if ($Python) { & $Python -m venv $unifiedVenv }
    else { & py -3.12 -m venv $unifiedVenv }
    if ($LASTEXITCODE -ne 0) { throw '创建 Python 3.12 虚拟环境失败。可用 -Python 指定解释器绝对路径。' }
}
& $unifiedPython -m pip install 'torch==2.11.0' --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { throw '安装 CUDA 12.8 PyTorch 失败。' }
& $unifiedPython -m pip install -r "$PSScriptRoot\requirements.txt"
if ($LASTEXITCODE -ne 0) { throw '安装运行依赖失败。' }
& $unifiedPython -B -c "import torch, mjlab, wheelleg_motor_load_v2; print('torch:', torch.__version__, 'CUDA:', torch.cuda.is_available()); print('mjlab:', mjlab.__file__); print('actor:', wheelleg_motor_load_v2.get_obs_spec()['actor_dim'])"
if ($LASTEXITCODE -ne 0) { throw '依赖导入检查失败。' }
Write-Output '环境安装完成。执行 .\run_motor_load_v2.ps1 smoke --num-envs 4 --steps 40 --ppo-updates 2 --output logs/first_smoke 验证。'
