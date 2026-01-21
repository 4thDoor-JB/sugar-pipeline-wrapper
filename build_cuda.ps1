$env:TORCH_CUDA_ARCH_LIST = "8.9"
$env:DISTUTILS_USE_SDK = "1"
$env:CUDA_HOME = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1"
$env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1"
$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin;" + $env:PATH

& 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\Tools\Launch-VsDevShell.ps1' -Arch amd64 -SkipAutomaticLocation 2>$null

Set-Location 'C:\Users\jordo\dev\Gaussian_sugar\submodules\SuGaR\gaussian_splatting\submodules\diff-gaussian-rasterization'
& 'C:\Users\jordo\dev\Gaussian_sugar\.venv\Scripts\pip.exe' install . --no-build-isolation

Set-Location 'C:\Users\jordo\dev\Gaussian_sugar\submodules\SuGaR\gaussian_splatting\submodules\simple-knn'
& 'C:\Users\jordo\dev\Gaussian_sugar\.venv\Scripts\pip.exe' install . --no-build-isolation
