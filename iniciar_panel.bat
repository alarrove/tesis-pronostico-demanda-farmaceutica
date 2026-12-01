@echo off
cd /d "%~dp0"

rem Si el proyecto usa un entorno virtual en .venv, se toma de ahi.
rem Si no existe, se cae al lanzador py de Windows.
set PYTHON_EXE=.venv\Scripts\python.exe

if exist "%PYTHON_EXE%" (
    "%PYTHON_EXE%" panel_control.py %*
) else (
    py panel_control.py %*
)

if errorlevel 1 (
    echo.
    echo El panel se detuvo con error. Revisa el mensaje de arriba.
    pause
)
