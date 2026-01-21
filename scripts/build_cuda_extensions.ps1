# Gaussian Sugar - Build CUDA Extensions
# Prerequisites: CUDA Toolkit 11.8, Visual Studio Build Tools with C++

$ErrorActionPreference = "Stop"

# Set CUDA paths
$cudaPath = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8"
if (-not (Test-Path $cudaPath)) {
    Write-Host "[ERROR] CUDA 11.8 not found. Run check_prerequisites.ps1 first." -ForegroundColor Red
    exit 1
}

$env:CUDA_HOME = $cudaPath
$env:CUDA_PATH = $cudaPath
$env:PATH = "$cudaPath\bin;$env:PATH"

Write-Host "CUDA_HOME = $cudaPath" -ForegroundColor Cyan

# Activate venv
$projectRoot = "C:\Users\jordo\dev\Gaussian_sugar"
& "$projectRoot\.venv\Scripts\Activate.ps1"
Write-Host "Activated venv" -ForegroundColor Cyan

# Install build tools
Write-Host ""
Write-Host "Installing build dependencies..." -ForegroundColor Cyan
pip install ninja wheel setuptools --quiet

# Build simple-knn
Write-Host ""
Write-Host "========================================" -ForegroundColor Yellow
Write-Host "Building simple-knn..." -ForegroundColor Yellow
Write-Host "========================================" -ForegroundColor Yellow

$simpleKnn = "$projectRoot\submodules\SuGaR\gaussian_splatting\submodules\simple-knn"
Push-Location $simpleKnn
pip install . 2>&1 | ForEach-Object { Write-Host $_ }
$simpleKnnResult = $LASTEXITCODE
Pop-Location

if ($simpleKnnResult -eq 0) {
    Write-Host "[OK] simple-knn built!" -ForegroundColor Green
} else {
    Write-Host "[FAILED] simple-knn build failed" -ForegroundColor Red
}

# Build diff-gaussian-rasterization  
Write-Host ""
Write-Host "========================================" -ForegroundColor Yellow
Write-Host "Building diff-gaussian-rasterization..." -ForegroundColor Yellow
Write-Host "========================================" -ForegroundColor Yellow

$diffGauss = "$projectRoot\submodules\SuGaR\gaussian_splatting\submodules\diff-gaussian-rasterization"
Push-Location $diffGauss
pip install . 2>&1 | ForEach-Object { Write-Host $_ }
$diffGaussResult = $LASTEXITCODE
Pop-Location

if ($diffGaussResult -eq 0) {
    Write-Host "[OK] diff-gaussian-rasterization built!" -ForegroundColor Green
} else {
    Write-Host "[FAILED] diff-gaussian-rasterization build failed" -ForegroundColor Red
}

# Verify
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Verification" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

python -c "import simple_knn; print('[OK] simple_knn')" 2>&1
python -c "import diff_gaussian_rasterization; print('[OK] diff_gaussian_rasterization')" 2>&1

Write-Host ""
Write-Host "Done!" -ForegroundColor Green
