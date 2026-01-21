@echo off
setlocal

echo ========================================
echo Setting up Visual Studio environment...
echo ========================================
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 (
    echo [ERROR] Failed to initialize VS environment
    exit /b 1
)

set DISTUTILS_USE_SDK=1
set PY_VCRUNTIME_REDIST=1

echo.
echo ========================================
echo Setting CUDA environment...
echo ========================================
set CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8
set CUDA_PATH=%CUDA_HOME%

echo.
echo Activating venv...
call C:\Users\jordo\dev\Gaussian_sugar\.venv\Scripts\activate.bat

echo.
echo cl.exe location:
where cl.exe
echo.
echo nvcc location:
where nvcc

echo.
echo ========================================
echo Building simple-knn with setup.py...
echo ========================================
cd /d C:\Users\jordo\dev\Gaussian_sugar\submodules\SuGaR\gaussian_splatting\submodules\simple-knn

REM Clean previous build
if exist build rmdir /s /q build
if exist simple_knn.egg-info rmdir /s /q simple_knn.egg-info
if exist dist rmdir /s /q dist

python setup.py build_ext --inplace
if errorlevel 1 (
    echo [ERROR] simple-knn build_ext failed
    exit /b 1
)

python setup.py install
if errorlevel 1 (
    echo [ERROR] simple-knn install failed
    exit /b 1
)
echo [OK] simple-knn built and installed

echo.
echo ========================================
echo Building diff-gaussian-rasterization with setup.py...
echo ========================================
cd /d C:\Users\jordo\dev\Gaussian_sugar\submodules\SuGaR\gaussian_splatting\submodules\diff-gaussian-rasterization

REM Clean previous build
if exist build rmdir /s /q build
if exist diff_gaussian_rasterization.egg-info rmdir /s /q diff_gaussian_rasterization.egg-info
if exist dist rmdir /s /q dist

python setup.py build_ext --inplace
if errorlevel 1 (
    echo [ERROR] diff-gaussian-rasterization build_ext failed
    exit /b 1
)

python setup.py install
if errorlevel 1 (
    echo [ERROR] diff-gaussian-rasterization install failed
    exit /b 1
)
echo [OK] diff-gaussian-rasterization built and installed

echo.
echo ========================================
echo Verifying...
echo ========================================
python -c "import simple_knn; print('[OK] simple_knn')"
python -c "import diff_gaussian_rasterization; print('[OK] diff_gaussian_rasterization')"

echo.
echo Done!
