@echo off
chcp 65001 >nul
setlocal EnableExtensions
title HoloDreams-Auto 可视化启动器

set "SCRIPT_DIR=%~dp0"
set "WORK_DIR=%SCRIPT_DIR:~0,-1%"
cd /d "%SCRIPT_DIR%"
set "PYTHONPATH=%WORK_DIR%"

set "PY_EXE="
if exist "%SCRIPT_DIR%.venv\Scripts\python.exe" call :try_py "%SCRIPT_DIR%.venv\Scripts\python.exe"
if not defined PY_EXE if exist "%SCRIPT_DIR%venv\Scripts\python.exe" call :try_py "%SCRIPT_DIR%venv\Scripts\python.exe"

if not defined PY_EXE (
    for /f "delims=" %%P in ('where python 2^>nul') do call :try_py "%%P"
)

if not defined PY_EXE (
    for /f "delims=" %%P in ('py -3 -c "import sys; print(sys.executable)" 2^>nul') do call :try_py "%%P"
)

if not defined PY_EXE goto :no_python
if not exist "%SCRIPT_DIR%run_gui.pyw" goto :no_entry

echo [HoloDreams-Auto] 正在检查运行环境...
"%PY_EXE%" -c "import tkinter, customtkinter, holodreams_auto.gui"
if errorlevel 1 goto :dep_fail

call :resolve_pyw "%PY_EXE%"

echo [HoloDreams-Auto] 正在启动可视化窗口...
start "" /D "%WORK_DIR%" "%PYW_EXE%" "%SCRIPT_DIR%run_gui.pyw"
exit /b 0

:no_python
echo [错误] 未找到可用的 Python 3 解释器。
echo 请先安装 Python 3 并执行: pip install -r requirements.txt
pause
exit /b 1

:no_entry
echo [错误] 未找到启动入口: "%SCRIPT_DIR%run_gui.pyw"
pause
exit /b 1

:dep_fail
echo.
echo [错误] 可视化界面依赖缺失或加载失败，当前 Python: %PY_EXE%
echo 请先运行: "%PY_EXE%" -m pip install -r requirements.txt
pause
exit /b 1

:try_py
if defined PY_EXE goto :eof
set "CAND=%~1"
if not exist "%CAND%" goto :eof
if /I not "%CAND:WindowsApps=%"=="%CAND%" goto :eof
"%CAND%" -c "import sys" >nul 2>&1
if errorlevel 1 goto :eof
set "PY_EXE=%CAND%"
goto :eof

:resolve_pyw
set "PYW_EXE=%~dp1pythonw.exe"
if not exist "%PYW_EXE%" set "PYW_EXE=%~1"
goto :eof
