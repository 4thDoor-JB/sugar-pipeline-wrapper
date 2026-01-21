@echo off
setlocal enabledelayedexpansion

echo ========================================
echo Setting up Visual Studio environment...
echo ========================================
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 (
    echo [ERROR] Failed to initialize VS environment
    exit /b 1
)

echo.
echo cl.exe found at:
where cl.exe
if errorlevel 1 (
    echo [ERROR] cl.exe not found
    exit /b 1
)

echo.
echo ========================================
echo Setting CUDA environment...
echo ========================================
set CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8
set CUDA_PATH=%CUDA_HOME%
set PATH=%CUDA_HOME%\bin;%PATH%
echo CUDA_HOME=%CUDA_HOME%

echo.
echo ========================================
echo Setting build environment variables...
echo ========================================
set DISTUTILS_USE_SDK=1
set PY_VCRUNTIME_REDIST=1
echo DISTUTILS_USE_SDK=%DISTUTILS_USE_SDK%

echo.
echo ========================================
echo Activating Python venv...
echo ========================================
call C:\Users\jordo\dev\Gaussian_sugar\.venv\Scripts\activate.bat

echo.
echo ========================================
echo Building simple-knn...
echo ========================================
cd /d C:\Users\jordo\dev\Gaussian_sugar\submodules\SuGaR\gaussian_splatting\submodules\simple-knn
pip install . --no-build-isolation
if errorlevel 1 (
    echo [ERROR] simple-knn build failed
    exit /b 1
)
echo [OK] simple-knn built successfully

echo.
echo ========================================
echo Building diff-gaussian-rasterization...
echo ========================================
cd /d C:\Users\jordo\dev\Gaussian_sugar\submodules\SuGaR\gaussian_splatting\submodules\diff-gaussian-rasterization
pip install . --no-build-isolation
if errorlevel 1 (
    echo [ERROR] diff-gaussian-rasterization build failed
    exit /b 1
)
echo [OK] diff-gaussian-rasterization built successfully

echo.
echo ========================================
echo Verifying installations...
echo ========================================
python -c "import simple_knn; print('[OK] simple_knn imported successfully')"
python -c "import diff_gaussian_rasterization; print('[OK] diff_gaussian_rasterization imported successfully')"

echo.
echo ========================================
echo Build complete!
echo ========================================
