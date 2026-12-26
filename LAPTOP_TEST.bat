@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Research assistant - laptop test
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "HERE=%~dp0"
echo ==============================================================
echo  Research assistant - laptop test
echo  Everything is kept in this folder:
echo    %HERE%
echo  Your other files are not touched.
echo  You can close this window at any time and run it again later:
echo  it goes on where it stopped.
echo ==============================================================
echo.

rem ---------------------------------------------------------- 1. check programs
echo Step 1 of 6: checking Python 3.11, Git and Ollama
set "PY="
py -3.11 -c "import sys" >nul 2>&1
if not errorlevel 1 set "PY=py -3.11"
if defined PY goto :py_ok
python -c "import sys; sys.exit(0 if sys.version_info[:2]==(3,11) else 1)" >nul 2>&1
if not errorlevel 1 set "PY=python"
:py_ok
set "MISSING=0"
if defined PY goto :check_git
echo.
echo   Python 3.11 is missing. Download the Windows installer here:
echo     https://www.python.org/downloads/release/python-3119/
echo   Choose "Windows installer 64-bit". On the first screen tick
echo   "Add python.exe to PATH", then click Install Now.
set "MISSING=1"
:check_git
git --version >nul 2>&1
if not errorlevel 1 goto :check_ollama
echo.
echo   Git is missing. Download it here:
echo     https://git-scm.com/downloads/win
echo   Run the installer and keep the default choices.
set "MISSING=1"
:check_ollama
ollama --version >nul 2>&1
if not errorlevel 1 goto :checks_done
echo.
echo   Ollama is missing. Download it here:
echo     https://ollama.com/download/windows
echo   Run OllamaSetup.exe. Ollama then runs in the background.
set "MISSING=1"
:checks_done
if "%MISSING%"=="0" goto :all_found
echo.
echo Install the missing program(s), then double-click LAPTOP_TEST.bat again.
echo Nothing was downloaded or installed by this test.
pause
exit /b 1
:all_found
echo   Python 3.11, Git and Ollama are installed.
echo.

rem ---------------------------------------------------------- 2. what will be downloaded
if not exist "laptop_test_data" mkdir "laptop_test_data"
set "NEED=0"
set "S_PKG=to download"
set "S_MODEL=to download"
if exist "laptop_test_data\packages_ok.txt" (set "S_PKG=already done") else (set "NEED=1")
ollama list 2>nul | findstr /B /C:"qwen2.5:3b" >nul
if not errorlevel 1 (set "S_MODEL=already done") else (set "NEED=1")
echo Step 2 of 6: what this test downloads
echo   Python packages: PyMuPDF, PyYAML, wordfreq, ChromaDB
echo     and their helpers, about 225 MB ............ %S_PKG%
echo   ChromaDB's small search model, about 83 MB ... downloaded in step 5
echo   Language model qwen2.5:3b, about 1.9 GB ...... %S_MODEL%
echo   8 public test papers from arxiv.org, 11 MB ... downloaded in step 4
echo   Total: about 2.2 GB to download, about 2.7 GB on disk.
echo.
echo   Where it goes: the packages go into .venv and the papers and
echo   search data into laptop_test_data, both inside this folder.
echo   Only the language model goes into Ollama's own model folder
echo   (normally C:\Users\your name\.ollama), where Ollama keeps models.
echo.
if "%NEED%"=="0" goto :setup
choice /C YN /N /M "Download and install now? Press Y for yes or N for no: "
if errorlevel 2 goto :said_no
goto :setup
:said_no
echo Nothing was downloaded or installed. Run LAPTOP_TEST.bat again when ready.
pause
exit /b 0

rem ---------------------------------------------------------- 3. set up
:setup
echo.
echo Step 3 of 6: setting up the app, ChromaDB and qwen2.5:3b
if exist ".venv\Scripts\python.exe" goto :venv_ok
echo   making a private Python folder (.venv) here
%PY% -m venv .venv
if errorlevel 1 goto :fail_venv
:venv_ok
if exist "laptop_test_data\packages_ok.txt" goto :pkgs_ok
echo   installing Python packages into .venv (this can take a while)
".venv\Scripts\python.exe" -m pip install --no-cache-dir -r "laptop_test\requirements-laptop.txt"
if errorlevel 1 goto :fail_pip
echo installed> "laptop_test_data\packages_ok.txt"
:pkgs_ok
echo   Python packages are installed.
ollama list 2>nul | findstr /B /C:"qwen2.5:3b" >nul
if not errorlevel 1 goto :model_ok
echo   downloading qwen2.5:3b through Ollama (about 1.9 GB)
ollama pull qwen2.5:3b
if errorlevel 1 goto :fail_model
:model_ok
echo   qwen2.5:3b is ready.
echo.

rem ---------------------------------------------------------- 4-6. papers, index, questions
".venv\Scripts\python.exe" -m eval.laptop_test
set "RC=%ERRORLEVEL%"
echo.
if exist "laptop_test_result.txt" echo The result is in laptop_test_result.txt in this folder.
if "%RC%"=="0" echo All done. Please send laptop_test_result.txt back.
if not "%RC%"=="0" echo The test stopped early. Run LAPTOP_TEST.bat again to continue.
pause
exit /b %RC%

:fail_venv
echo Could not make the .venv folder with Python 3.11. Nothing else was changed.
pause
exit /b 1
:fail_pip
echo Installing the Python packages stopped. Check the internet connection
echo and run LAPTOP_TEST.bat again; it goes on from here.
pause
exit /b 1
:fail_model
echo Downloading qwen2.5:3b stopped. Open the Ollama app from the Start menu,
echo check the internet connection, and run LAPTOP_TEST.bat again.
pause
exit /b 1
