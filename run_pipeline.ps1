$env:PATH = "C:\Users\jordo\dev\Gaussian_sugar\colmap\COLMAP-3.9.1-windows-cuda\lib;C:\Users\jordo\dev\Gaussian_sugar\colmap\COLMAP-3.9.1-windows-cuda\bin;" + $env:PATH
$env:QT_PLUGIN_PATH = "C:\Users\jordo\dev\Gaussian_sugar\colmap\COLMAP-3.9.1-windows-cuda\lib\plugins"

Write-Host "Checking COLMAP..."
colmap help

Write-Host "Running Pipeline..."
python -m sugar_wrapper.cli run --images big_photoset_subset --output output_subset --quality draft --verbose
