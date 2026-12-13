@echo off
REM Build + run the C++ CAN self-test (Windows / MSVC)
setlocal
cd /d "%~dp0"

set "VCVARS="
for %%P in (
  "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
  "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
  "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
  "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
) do (
  if exist %%P set "VCVARS=%%~P"
)
if not defined VCVARS (
  echo [ERROR] vcvars64.bat not found. Install VS2022 "Desktop development with C++".
  exit /b 1
)
call "%VCVARS%" >nul
if not exist build mkdir build

echo [1/2] compiling...
cl /nologo /utf-8 /std:c++17 /EHsc /W3 /Iinclude src\rs03_frame.cpp src\socketcan_transport.cpp src\dm_serial_transport.cpp src\loopback_transport.cpp src\counting_transport.cpp src\selftest.cpp /Fe:build\can_selftest.exe /Fo:build\
if errorlevel 1 (
  echo [ERROR] compile failed
  exit /b 1
)

echo.
echo [2/2] running self-test...
build\can_selftest.exe %*
exit /b %errorlevel%