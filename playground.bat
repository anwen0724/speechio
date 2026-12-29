@echo off
setlocal
pushd "%~dp0" || exit /b 1
where uv >nul 2>&1
if errorlevel 1 (
    echo Install uv and restart this launcher. See README.md.
    popd
    pause
    exit /b 1
)
uv run --locked -m apps.playground --device cuda --open-browser %*
set "status=%errorlevel%"
popd
if not "%status%"=="0" pause
exit /b %status%
