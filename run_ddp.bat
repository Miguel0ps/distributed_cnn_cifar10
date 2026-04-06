@echo off
REM DDP Training Launcher for Windows
REM Usage: run_ddp.bat [world_size] [master_addr] [master_port]

if "%~1"=="" (
    set WORLD_SIZE=2
) else (
    set WORLD_SIZE=%~1
)

if "%~2"=="" (
    set MASTER_ADDR=127.0.0.1
) else (
    set MASTER_ADDR=%~2
)

if "%~3"=="" (
    set MASTER_PORT=29500
) else (
    set MASTER_PORT=%~3
)

echo Starting DDP training with %WORLD_SIZE% processes on %MASTER_ADDR%:%MASTER_PORT%

set MASTER_ADDR=%MASTER_ADDR%
set MASTER_PORT=%MASTER_PORT%
set WORLD_SIZE=%WORLD_SIZE%

python main.py