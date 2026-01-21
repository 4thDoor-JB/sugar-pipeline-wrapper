# Gaussian Sugar - Build Prerequisites Checklist
# Run this first to see what's missing

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Build Prerequisites Check" -ForegroundColor Cyan  
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

$allGood = $true

# 1. Check CUDA Toolkit
Write-Host "[1] CUDA Toolkit 11.8" -ForegroundColor White
$cudaPath = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8"
if (Test-Path $cudaPath) {
    Write-Host "    [OK] Found at $cudaPath" -ForegroundColor Green
} else {
    Write-Host "    [MISSING]" -ForegroundColor Red
    Write-Host "    Download: https://developer.nvidia.com/cuda-11-8-0-download-archive" -ForegroundColor Yellow
    Write-Host "    Select: Windows > x86_64 > 11 > exe (local)" -ForegroundColor Yellow
    $allGood = $false
}

# 2. Check Visual Studio Build Tools
Write-Host ""
Write-Host "[2] Visual Studio Build Tools (C++ workload)" -ForegroundColor White
$vsInstaller = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vsFound = $false

if (Test-Path $vsInstaller) {
    $vsPath = & $vsInstaller -latest -property installationPath 2>$null
    if ($vsPath -and (Test-Path "$vsPath\VC\Tools\MSVC")) {
        Write-Host "    [OK] Found at $vsPath" -ForegroundColor Green
        $vsFound = $true
    }
}

if (-not $vsFound) {
    # Check alternative locations
    $altPaths = @(
        "C:\Program Files\Microsoft Visual Studio\2022\Community",
        "C:\Program Files\Microsoft Visual Studio\2022\Professional", 
        "C:\Program Files\Microsoft Visual Studio\2022\Enterprise",
        "C:\Program Files\Microsoft Visual Studio\2022\BuildTools"
    )
    foreach ($path in $altPaths) {
        if (Test-Path "$path\VC\Tools\MSVC") {
            Write-Host "    [OK] Found at $path" -ForegroundColor Green
            $vsFound = $true
            break
        }
    }
}

if (-not $vsFound) {
    Write-Host "    [MISSING]" -ForegroundColor Red
    Write-Host "    Download: https://visualstudio.microsoft.com/visual-cpp-build-tools/" -ForegroundColor Yellow
    Write-Host '    Install with "Desktop development with C++" workload' -ForegroundColor Yellow
    $allGood = $false
}

# 3. Check Python venv
Write-Host ""
Write-Host "[3] Python Virtual Environment" -ForegroundColor White
$venvPython = "C:\Users\jordo\dev\Gaussian_sugar\.venv\Scripts\python.exe"
if (Test-Path $venvPython) {
    $pyVer = & $venvPython --version 2>&1
    Write-Host "    [OK] $pyVer" -ForegroundColor Green
} else {
    Write-Host "    [MISSING] .venv not found" -ForegroundColor Red
    $allGood = $false
}

# 4. Check PyTorch in venv
Write-Host ""
Write-Host "[4] PyTorch with CUDA" -ForegroundColor White
if (Test-Path $venvPython) {
    try {
        $torchVer = & $venvPython -c "import torch; print(f'torch {torch.__version__}, CUDA {torch.version.cuda}')" 2>&1
        if ($torchVer -match "torch") {
            Write-Host "    [OK] $torchVer" -ForegroundColor Green
        } else {
            Write-Host "    [MISSING] PyTorch not installed" -ForegroundColor Red
            Write-Host "    Run: pip install torch==2.1.0+cu118 -f https://download.pytorch.org/whl/cu118" -ForegroundColor Yellow
            $allGood = $false
        }
    } catch {
        Write-Host "    [MISSING] PyTorch not installed" -ForegroundColor Red
        $allGood = $false
    }
}

# Summary
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
if ($allGood) {
    Write-Host "  All prerequisites met!" -ForegroundColor Green
    Write-Host "  Run: .\scripts\build_cuda_extensions.ps1" -ForegroundColor White
} else {
    Write-Host "  Missing prerequisites - see above" -ForegroundColor Red
}
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
