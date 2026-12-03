@echo off
rem Copyright 2026 Shaun Ansari
rem
rem Licensed under the Apache License, Version 2.0 (the "License");
rem you may not use this file except in compliance with the License.
rem You may obtain a copy of the License at
rem
rem     http://www.apache.org/licenses/LICENSE-2.0
rem
rem Unless required by applicable law or agreed to in writing, software
rem distributed under the License is distributed on an "AS IS" BASIS,
rem WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
rem See the License for the specific language governing permissions and
rem limitations under the License.

rem Starts the Polaris viewer: serves this folder on 127.0.0.1 (port 8080, or the next free one)
rem and opens Chrome, else Edge, else your default browser. Needs Python 3 and nothing else.
rem Drag a .glb file onto this file to open it. Any other arguments go to `helper.py serve`
rem (for example --port 9000, --no-open or --browser edge). Close this window to stop.
setlocal
set "PY="

rem Find a real Python 3: the py launcher first, then python. The Microsoft Store stub named
rem python answers when Python is not installed but prints no "3", so it is skipped.
for /f "delims=" %%v in ('py -3 -c "print(3)" 2^>nul') do if "%%v"=="3" set "PY=py -3"
if defined PY goto havepy
for /f "delims=" %%v in ('python -c "print(3)" 2^>nul') do if "%%v"=="3" set "PY=python"
if defined PY goto havepy
goto nopy

:havepy
if "%~1"=="" goto plain
set "FIRST=%~1"
if "%FIRST:~0,1%"=="-" goto flags
%PY% -I "%~dp0tools\helper.py" serve --file "%~1"
goto done
:flags
%PY% -I "%~dp0tools\helper.py" serve %*
goto done
:plain
%PY% -I "%~dp0tools\helper.py" serve
:done
if errorlevel 1 pause
exit /b %errorlevel%

:nopy
echo.
echo Polaris needs Python 3, and it was not found on this computer.
echo.
echo   1. Get Python 3 from https://www.python.org/downloads/
echo   2. In the installer, tick "Add python.exe to PATH" before you click Install.
echo   3. Double-click start-polaris.cmd again.
echo.
echo Nothing was downloaded, installed or changed.
echo.
pause
exit /b 1
