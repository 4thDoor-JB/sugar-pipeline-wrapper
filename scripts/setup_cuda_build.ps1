# Gaussian Sugar - CUDA Build Setup Script
# This script helps set up the build environment for simple-knn and diff-gaussian-rasterization

$ErrorActionPreference = "Stop"

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Gaussian Sugar - CUDA Build Setup" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check for CUDA Toolkit
$cudaPath = $null
$cudaVersions = @("11.8", "12.1", "12.4")

foreach ($ver in $cudaVersions) {
    $testPath = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v$ver"
    if (Test-Path $testPath) {
        $cudaPath = $testPath
        Write-Host "[OK] Found CUDA Toolkit $ver at $testPath" -ForegroundColor Green
        break
    }
}

if (-not $cudaPath) {
    Write-Host "[MISSING] CUDA Toolkit not found!" -ForegroundColor Red
    Write-Host ""
    Write-Host "You need to install CUDA Toolkit 11.8 to match your PyTorch version." -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Download from:" -ForegroundColor White
    Write-Host "  https://developer.nvidia.com/cuda-11-8-0-download-archive" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Select: Windows > x86_64 > 11 > exe (local)" -ForegroundColor White
    Write-Host ""
    Write-Host "After installation, run this script again." -ForegroundColor Yellow
    exit 1
}

# Check for Visual Studio Build Tools
$vsWhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vsInstalled = $false

if (Test-Path $vsWhere) {
    $vsPath = & $vsWhere -latest -property installationPath 2>$null
    if ($vsPath) {
        $clPath = Join-Path $vsPath "VC\Tools\MSVC"
        if (Test-Path $clPath) {
            Write-Host "[OK] Found Visual Studio/Build Tools at $vsPath" -ForegroundColor Green
            $vsInstalled = $true
        }
    }
}

if (-not $vsInstalled) {
    Write-Host "[MISSING] Visual Studio Build Tools not found!" -ForegroundColor Red
    Write-Host ""
    Write-Host "You need Visual Studio Build Tools 2022 with C++ workload." -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Download from:" -ForegroundColor White
    Write-Host "  https://visualstudio.microsoft.com/visual-cpp-build-tools/" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "During installation, select:" -ForegroundColor White
    Write-Host '  - "Desktop development with C++"' -ForegroundColor Yellow
    Write-Host ""
    exit 1
}

# Check nvcc
$nvcc = Join-Path $cudaPath "bin\nvcc.exe"
if (-not (Test-Path $nvcc)) {
    Write-Host "[ERROR] nvcc.exe not found at $nvcc" -ForegroundColor Red
    exit 1
}

Write-Host "[OK] Found nvcc at $nvcc" -ForegroundColor Green
Write-Host ""

# Set environment variables
$env:CUDA_HOME = $cudaPath
$env:CUDA_PATH = $cudaPath
$env:PATH = "$cudaPath\bin;$env:PATH"

Write-Host "Environment configured:" -ForegroundColor Cyan
Write-Host "  CUDA_HOME = $cudaPath" -ForegroundColor White
Write-Host "  CUDA_PATH = $cudaPath" -ForegroundColor White
Write-Host ""

# Activate venv
$venvPath = "C:\Users\jordo\dev\Gaussian_sugar\.venv"
$activateScript = Join-Path $venvPath "Scripts\Activate.ps1"

if (-not (Test-Path $activateScript)) {
    Write-Host "[ERROR] Virtual environment not found at $venvPath" -ForegroundColor Red
    exit 1
}

Write-Host "Activating virtual environment..." -ForegroundColor Cyan
& $activateScript

# Verify torch installation
Write-Host "Checking PyTorch installation..." -ForegroundColor Cyan
$torchVersion = python -c "import torch; print(torch.__version__)" 2>$null
$cudaVersion = python -c "import torch; print(torch.version.cuda)" 2>$null

if ($torchVersion) {
    Write-Host "[OK] PyTorch version: $torchVersion" -ForegroundColor Green
    Write-Host "[OK] PyTorch CUDA version: $cudaVersion" -ForegroundColor Green
} else {
    Write-Host "[ERROR] PyTorch not installed in venv!" -ForegroundColor Red
    Write-Host "Run: pip install torch==2.1.0+cu118 -f https://download.pytorch.org/whl/torch_stable.html" -ForegroundColor Yellow
    exit 1
}

# Install ninja
Write-Host ""
Write-Host "Installing ninja build tool..." -ForegroundColor Cyan
pip install ninja --quiet

# Build simple-knn
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Building simple-knn" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

$simpleKnnPath = "C:\Users\jordo\dev\Gaussian_sugar\submodules\SuGaR\gaussian_splatting\submodules\simple-knn"
Push-Location $simpleKnnPath

try {
    pip install . --verbose
    Write-Host "[OK] simple-knn built successfully!" -ForegroundColor Green
} catch {
    Write-Host "[ERROR] simple-knn build failed!" -ForegroundColor Red
    Write-Host $_.Exception.Message -ForegroundColor Red
    Pop-Location
    exit 1
}

Pop-Location

# Build diff-gaussian-rasterization
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Building diff-gaussian-rasterization" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

$diffGaussPath = "C:\Users\jordo\dev\Gaussian_sugar\submodules\SuGaR\gaussian_splatting\submodules\diff-gaussian-rasterization"
Push-Location $diffGaussPath

try {
    pip install . --verbose
    Write-Host "[OK] diff-gaussian-rasterization built successfully!" -ForegroundColor Green
} catch {
    Write-Host "[ERROR] diff-gaussian-rasterization build failed!" -ForegroundColor Red
    Write-Host $_.Exception.Message -ForegroundColor Red
    Pop-Location
    exit 1
}

Pop-Location

# Verify installations
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Verifying installations" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

$simpleKnnOk = python -c "import simple_knn; print('simple_knn OK')" 2>$null
$diffGaussOk = python -c "import diff_gaussian_rasterization; print('diff_gaussian_rasterization OK')" 2>$null

if ($simpleKnnOk) {
    Write-Host "[OK] simple_knn imported successfully" -ForegroundColor Green
} else {
    Write-Host "[WARN] simple_knn import failed" -ForegroundColor Yellow
}

if ($diffGaussOk) {
    Write-Host "[OK] diff_gaussian_rasterization imported successfully" -ForegroundColor Green
} else {
    Write-Host "[WARN] diff_gaussian_rasterization import failed" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host "  Setup Complete!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
