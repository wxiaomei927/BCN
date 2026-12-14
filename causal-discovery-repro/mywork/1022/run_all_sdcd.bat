@echo off
REM ============================================================
REM run_all_sdcd.bat  --  run SDCD on d10 / d20 / d30 sequentially
REM Each dataset: 10 seeds. Expect ~1 hour in total on CPU.
REM Log file: sdcd_run.log (same folder)
REM ============================================================

cd /d D:\code\causal-discovery-repro\mywork\1022

echo ============================================================
echo  SDCD batch run started: %date% %time%
echo  Expect about 1 hour. Do not close this window.
echo  To stop early: close this window or press Ctrl+C
echo ============================================================
echo.

REM ---- 1/3  d10 ----
echo [1/3] d10 start  %time%
D:\code\envs\sdcd\Scripts\python.exe run_batch.py sdcd 10 d10
echo [1/3] d10 done  %time%
echo.

REM ---- 2/3  d20 ----
echo [2/3] d20 start  %time%
D:\code\envs\sdcd\Scripts\python.exe run_batch.py sdcd 10 d20
echo [2/3] d20 done  %time%
echo.

REM ---- 3/3  d30 ----
echo [3/3] d30 start  %time%
D:\code\envs\sdcd\Scripts\python.exe run_batch.py sdcd 10 d30
echo [3/3] d30 done  %time%
echo.

REM ---- build excel ----
echo Building Excel table...
D:\develop\Anaconda\python.exe make_xlsx.py

echo.
echo ============================================================
echo  All done:  %date% %time%
echo  Result file: results\因果发现三方法实验结果.xlsx
echo ============================================================

REM keep the window open so you can read the result
pause