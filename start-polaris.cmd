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

rem Starts the Polaris viewer: serves this folder on 127.0.0.1 and opens your default browser.
rem Drag a .glb file onto this file to open it. Any other arguments go to `helper.py serve`
rem (for example --port 8080 or --no-open). Press Ctrl-C to stop.
if "%~1"=="" goto plain
set "FIRST=%~1"
if "%FIRST:~0,1%"=="-" goto flags
python -I "%~dp0tools\helper.py" serve --file "%~1"
goto done
:flags
python -I "%~dp0tools\helper.py" serve %*
goto done
:plain
python -I "%~dp0tools\helper.py" serve
:done
if errorlevel 1 pause
