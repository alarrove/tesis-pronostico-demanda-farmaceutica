@echo off
setlocal
cd /d "%~dp0"
echo ============================================================
echo  Instalacion del proyecto - Trabajo Integrador
echo  Alejandro Arroyave
echo ============================================================
echo.

rem 1. Elegir Python. El proyecto esta probado con 3.13 y con 3.12.
set PY=
py -3.13 --version >nul 2>&1 && set PY=py -3.13
if not defined PY (
    py -3.12 --version >nul 2>&1 && set PY=py -3.12
)
if not defined PY (
    py --version >nul 2>&1 && set PY=py
    if defined PY (
        echo Aviso: no se encontro Python 3.13 ni 3.12. Se usara la version disponible.
        echo El proyecto esta probado con 3.12 y 3.13; con otras, alguna libreria podria fallar.
        echo.
    )
)
if not defined PY (
    echo No se encontro Python. Instala Python 3.13 desde python.org
    echo y marca la opcion "Add python.exe to PATH". Luego vuelve a ejecutar este archivo.
    pause
    exit /b 1
)
echo Usando: %PY%
%PY% --version
echo.

rem 2. Entorno virtual propio del proyecto, para no mezclar librerias
if not exist ".venv\Scripts\python.exe" (
    echo Creando el entorno virtual en la carpeta .venv ...
    %PY% -m venv .venv
    if errorlevel 1 (
        echo No se pudo crear el entorno virtual.
        pause
        exit /b 1
    )
)

rem 3. Librerias
echo Instalando librerias. Puede tardar unos minutos...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo Fallo la instalacion de librerias. Revisa el mensaje de arriba.
    pause
    exit /b 1
)

rem 4. Carpetas de trabajo
if not exist "entradas" mkdir entradas
if not exist "salidas" mkdir salidas

echo.
echo ============================================================
echo  Listo.
echo  1. Coloca los archivos de datos en la carpeta "entradas",
echo     o cargalos despues desde el panel.
echo  2. Abre el panel con doble clic en iniciar_panel.bat
echo ============================================================
pause
