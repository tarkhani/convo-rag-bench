@echo off
where py >nul 2>nul && (py -3 -m ragzoo %*) || (python -m ragzoo %*)
