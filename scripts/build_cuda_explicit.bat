@echo off
setlocal

echo ========================================
echo Setting explicit compiler paths...
echo ========================================

REM Visual Studio paths
set MSVC_ROOT=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207
set SDK_ROOT=C:\Program Files (x86)\Windows Kits\10

REM Add compiler to PATH
set PATH=%MSVC_ROOT%\bin\Hostx64\x64;%PATH%
set PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;%PATH%

REM CUDA
set CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8
set CUDA_PATH=%CUDA_HOME%

REM For torch cpp_extension
set DISTUTILS_USE_SDK=1
set PY_VCRUNTIME_REDIST=1

REM Disable ninja to force MSVC build
set USE_NINJA=0
set TORCH_USE_NINJA=0

REM Set CC and CXX to full paths
set CC=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64\cl.exe
set CXX=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64\cl.exe

REM Include and Lib paths
set INCLUDE=%MSVC_ROOT%\include;%SDK_ROOT%\include\10.0.26100.0\ucrt;%SDK_ROOT%\include\10.0.26100.0\shared;%SDK_ROOT%\include\10.0.26100.0\um;%SDK_ROOT%\include\10.0.26100.0\winrt;%SDK_ROOT%\include\10.0.26100.0\cppwinrt;%INCLUDE%
set LIB=%MSVC_ROOT%\lib\x64;%SDK_ROOT%\lib\10.0.26100.0\ucrt\x64;%SDK_ROOT%\lib\10.0.26100.0\um\x64;%LIB%

echo Testing cl.exe...
where cl.exe
if errorlevel 1 (
    echo [ERROR] cl.exe not found in PATH
    exit /b 1
)

echo Testing nvcc...
where nvcc.exe
if errorlevel 1 (
    echo [ERROR] nvcc.exe not found in PATH
    exit /b 1
)

echo.
echo Activating venv...
call C:\Users\jordo\dev\Gaussian_sugar\.venv\Scripts\activate.bat

echo.
echo ========================================
echo Building simple-knn...
echo ========================================
cd /d C:\Users\jordo\dev\Gaussian_sugar\submodules\SuGaR\gaussian_splatting\submodules\simple-knn

REM Clean
if exist build rmdir /s /q build 2>nul
if exist simple_knn.egg-info rmdir /s /q simple_knn.egg-info 2>nul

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
echo [OK] simple-knn built

echo.
echo ========================================
echo Building diff-gaussian-rasterization...
echo ========================================
cd /d C:\Users\jordo\dev\Gaussian_sugar\submodules\SuGaR\gaussian_splatting\submodules\diff-gaussian-rasterization

REM Clean
if exist build rmdir /s /q build 2>nul
if exist diff_gaussian_rasterization.egg-info rmdir /s /q diff_gaussian_rasterization.egg-info 2>nul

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
echo [OK] diff-gaussian-rasterization built

echo.
echo ========================================
echo Verifying...
echo ========================================
python -c "import simple_knn; print('[OK] simple_knn')"
python -c "import diff_gaussian_rasterization; print('[OK] diff_gaussian_rasterization')"

echo.
echo Done!
