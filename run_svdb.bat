@echo off
REM ============================================================
REM  LTFAD - CPU-only run on the SVDB dataset (best_parameter.txt)
REM  Usage: run_svdb.bat   (or: run_svdb.bat --num_epochs 1)
REM ============================================================
setlocal
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] venv not found. Create it first: py -3.11 -m venv venv
    exit /b 1
)

if not exist "result" mkdir result
if not exist "checkpoints" mkdir checkpoints

"venv\Scripts\python.exe" main.py ^
  --dataset SVDB ^
  --data_path SVDB ^
  --input_c 1 ^
  --output_c 1 ^
  --win_size 105 ^
  --local_size 20 ^
  --global_size 60 ^
  --anormly_ratio 0.5 ^
  --r 0.3 ^
  --num_epochs 3 ^
  --batch_size 128 ^
  %*

endlocal
