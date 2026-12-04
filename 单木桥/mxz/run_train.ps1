# Single-beam (single plank bridge) training launcher.
# ASCII only: must stay valid under Windows PowerShell 5.1.
#
# Usage:
#   .\run_train.ps1
#   .\run_train.ps1 --agent.max-iterations 1000
#   $env:BEAM_STAGE="flat"; .\run_train.ps1
#   $env:BEAM_STAGE="low";  .\run_train.ps1 --agent.resume true
#
# Stages (env var BEAM_STAGE):
#   flat   no bridge at all: learn straight walking on flat ground
#   low    bridge 2-5 cm: learn the step-up and the 21 mm tyre overlap
#   mid    bridge 5-8 cm
#   full   bridge 6-10 cm (default)
#   final  fixed 10 cm, curriculum off (competition setting)
#
# Default: 2048 envs, 1000 iterations, task Robot-SingleBeam-RC-v0.

$ErrorActionPreference = "Continue"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = "D:\Data\RC\RC_QiangHuaXueXi\16DOF-WheelLeg-RL-main\.venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    Write-Error "Python not found: $Python"
}

$env:PYTHONPATH = Join-Path $ProjectRoot "src"

Set-Location $ProjectRoot

Write-Host "Project : $ProjectRoot"
Write-Host "Python  : $Python"
Write-Host "Task    : Robot-SingleBeam-RC-v0"
if ($env:BEAM_STAGE) { Write-Host "Stage   : $env:BEAM_STAGE" } else { Write-Host "Stage   : full (default)" }
Write-Host ""

& $Python (Join-Path $ProjectRoot "scripts\train.py") "Robot-SingleBeam-RC-v0" @args