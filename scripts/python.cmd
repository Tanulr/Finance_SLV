@echo off
setlocal
pushd "%~dp0.." || exit /b 1
set "VIRTUAL_ENV=%CD%\.venv"
if not exist "%VIRTUAL_ENV%\Scripts\python.exe" (
    echo Project Python is missing. Create .venv in the project root first. 1>&2
    popd
    exit /b 1
)
set "PATH=%VIRTUAL_ENV%\Scripts;%PATH%"
set "PYTHONNOUSERSITE=1"
set "PIP_REQUIRE_VIRTUALENV=true"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "TEMP=%CD%\.tmp"
set "TMP=%TEMP%"
set "TMPDIR=%TEMP%"
set "XDG_CACHE_HOME=%CD%\.cache"
set "PIP_CACHE_DIR=%XDG_CACHE_HOME%\pip"
set "MPLCONFIGDIR=%XDG_CACHE_HOME%\matplotlib"
set "IPYTHONDIR=%XDG_CACHE_HOME%\ipython"
set "JUPYTER_CONFIG_DIR=%XDG_CACHE_HOME%\jupyter\config"
set "JUPYTER_DATA_DIR=%XDG_CACHE_HOME%\jupyter\data"
set "JUPYTER_RUNTIME_DIR=%XDG_CACHE_HOME%\jupyter\runtime"
set "PYTHONPYCACHEPREFIX=%XDG_CACHE_HOME%\pycache"
set "PYTHONUSERBASE=%XDG_CACHE_HOME%\python-user"
set "TORCH_HOME=%XDG_CACHE_HOME%\torch"
set "CUDA_CACHE_PATH=%XDG_CACHE_HOME%\cuda"
set "HF_HOME=%XDG_CACHE_HOME%\huggingface"
set "NUMBA_CACHE_DIR=%XDG_CACHE_HOME%\numba"
set "OMP_NUM_THREADS=4"
set "MKL_NUM_THREADS=4"
set "CUBLAS_WORKSPACE_CONFIG=:4096:8"
if not exist "%TEMP%" mkdir "%TEMP%"
if not exist "%XDG_CACHE_HOME%" mkdir "%XDG_CACHE_HOME%"
"%VIRTUAL_ENV%\Scripts\python.exe" %*
set "PROJECT_PYTHON_EXIT_CODE=%ERRORLEVEL%"
popd
exit /b %PROJECT_PYTHON_EXIT_CODE%
