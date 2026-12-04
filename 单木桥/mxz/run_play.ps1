# Single-beam (single plank bridge) playback launcher.
# ASCII only: must stay valid under Windows PowerShell 5.1.
#
# Usage:
#   .\run_play.ps1
#   .\run_play.ps1 --checkpoint-file logs\rsl_rl\robot_single_beam_rc\<stamp>\model_1000.pt
#   .\run_play.ps1 --agent random
#
# Play mode: 1 env, fixed 10 cm bridge, curriculum off, no pushes.
# Press keys shown in the viser window to drive, or watch the policy.

$ErrorActionPreference = "Continue"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = "D:\Data\RC\RC_QiangHuaXueXi\16DOF-WheelLeg-RL-main\.venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    Write-Error "Python not found: $Python"
}

$env:PYTHONPATH = Join-Path $ProjectRoot "src"

Set-Location $ProjectRoot

& $Python (Join-Path $ProjectRoot "scripts\play.py") "Robot-SingleBeam-RC-v0" --agent trained @args