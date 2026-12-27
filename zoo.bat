@echo off
where py >nul 2>nul
if errorlevel 1 (python -m ragzoo %*) else (py -3 -m ragzoo %*)
