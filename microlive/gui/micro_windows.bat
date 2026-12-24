@echo off
setlocal
REM =======================================================
REM MicroLive GUI Launcher (Windows)
REM Activates the microlive conda environment and launches
REM MicroLive via the pip-installed entry point.
REM =======================================================

REM Avoid running inside System32 when launched as Administrator.
if /I "%CD%"=="%SystemRoot%\System32" cd /d "%USERPROFILE%"

set "CONDA_EXE_CMD="
where conda >nul 2>&1
if not errorlevel 1 (
    set "CONDA_EXE_CMD=conda"
) else (
    for %%D in (
        "%USERPROFILE%\anaconda3"
        "%USERPROFILE%\miniconda3"
        "%USERPROFILE%\miniforge3"
        "%USERPROFILE%\mambaforge"
        "%LOCALAPPDATA%\anaconda3"
        "%LOCALAPPDATA%\miniconda3"
        "%LOCALAPPDATA%\miniforge3"
        "%ProgramData%\anaconda3"
        "%ProgramData%\miniconda3"
        "%ProgramData%\miniforge3"
        "C:\anaconda3"
        "C:\miniconda3"
    ) do (
        if not defined CONDA_EXE_CMD if exist "%%~D\condabin\conda.bat" (
            set "CONDA_EXE_CMD=%%~D\condabin\conda.bat"
        )
    )
)

if not defined CONDA_EXE_CMD (
    echo Could not locate Conda in PATH or standard install folders.
    echo Please run this from Anaconda Prompt or install Anaconda/Miniconda.
    pause
    exit /b 1
)

call "%CONDA_EXE_CMD%" activate microlive
if errorlevel 1 (
    echo Failed to activate the 'microlive' conda environment.
    echo Create it with:
    echo   conda create -n microlive python=3.10 -y
    echo   conda activate microlive
    echo   pip install microlive
    pause
    exit /b 1
)

where microlive >nul 2>&1
if errorlevel 1 (
    echo The 'microlive' command was not found in the active environment.
    echo Install it with: pip install microlive
    pause
    exit /b 1
)

microlive
if errorlevel 1 (
    echo MicroLive exited with an error.
    pause
    exit /b 1
)
