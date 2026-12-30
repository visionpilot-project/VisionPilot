@echo off
setlocal

for %%I in ("%~dp0..") do set "PROJECT_ROOT=%%~fI"

set "PYTHONPATH=%PROJECT_ROOT%;%PROJECT_ROOT%\ufldv2;%PYTHONPATH%"

cd /d "%PROJECT_ROOT%"

python simulation\beamng.py

endlocal