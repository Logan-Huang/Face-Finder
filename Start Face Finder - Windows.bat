@echo off
rem Double-click to start Face Finder. Needs uv (https://docs.astral.sh/uv/).
rem pushd rather than cd: it also works when this folder is on a network drive.
pushd "%~dp0"
if errorlevel 1 goto badfolder

if not exist "pyproject.toml" goto nofiles

where uv >nul 2>nul
if not errorlevel 1 goto haveuv
if exist "%USERPROFILE%\.local\bin\uv.exe" goto adduvpath
goto nouv

:adduvpath
set "PATH=%USERPROFILE%\.local\bin;%PATH%"

:haveuv
echo Starting Face Finder. The first run takes a minute while it sets up.
echo Leave this window open while you use it. Close it to stop Face Finder.
echo.
uv run facefinder web %*
if errorlevel 1 goto failed
goto done

:nofiles
echo Face Finder can't find its files next to this launcher.
echo.
echo Most likely you double-clicked this file inside the ZIP preview.
echo Close this window, then right-click the downloaded ZIP and choose
echo "Extract All", and open the extracted folder.
echo Run this file from the folder that contains pyproject.toml and a
echo folder named facefinder. Don't move it out of that folder.
goto done

:badfolder
echo Could not open the folder this launcher is in.
echo Extract the ZIP first, then run this file from the extracted folder.
goto done

:nouv
echo Face Finder needs a free tool called uv, and it isn't installed yet.
echo.
echo Open PowerShell, paste this line, press Enter, then double-click this file again:
echo.
echo   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
goto done

:failed
echo.
echo Face Finder stopped with an error. The message above says why.

:done
echo.
pause
