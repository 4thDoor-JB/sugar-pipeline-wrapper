"""Build CUDA extensions for 3DGS/SuGaR"""
import os
import sys
import subprocess

# MSVC paths
MSVC_ROOT = r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207"
SDK_ROOT = r"C:\Program Files (x86)\Windows Kits\10"
CUDA_HOME = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"

def setup_environment():
    """Set up environment variables for MSVC compilation"""
    # PATH - add MSVC, CUDA, and Windows SDK binaries
    path_additions = [
        os.path.join(MSVC_ROOT, "bin", "Hostx64", "x64"),
        os.path.join(CUDA_HOME, "bin"),
        os.path.join(SDK_ROOT, "bin", "10.0.26100.0", "x64"),  # rc.exe location
    ]
    os.environ["PATH"] = ";".join(path_additions) + ";" + os.environ.get("PATH", "")

    # CUDA
    os.environ["CUDA_HOME"] = CUDA_HOME
    os.environ["CUDA_PATH"] = CUDA_HOME

    # MSVC settings
    os.environ["DISTUTILS_USE_SDK"] = "1"
    os.environ["PY_VCRUNTIME_REDIST"] = "1"

    # Set specific CUDA architecture for RTX 2080 Ti
    os.environ["TORCH_CUDA_ARCH_LIST"] = "7.5"
    os.environ["CUDAARCHS"] = "75"


    # Include paths
    include_paths = [
        os.path.join(MSVC_ROOT, "include"),
        os.path.join(SDK_ROOT, "include", "10.0.26100.0", "ucrt"),
        os.path.join(SDK_ROOT, "include", "10.0.26100.0", "shared"),
        os.path.join(SDK_ROOT, "include", "10.0.26100.0", "um"),
        os.path.join(SDK_ROOT, "include", "10.0.26100.0", "winrt"),
        os.path.join(SDK_ROOT, "include", "10.0.26100.0", "cppwinrt"),
    ]
    os.environ["INCLUDE"] = ";".join(include_paths)

    # Library paths
    lib_paths = [
        os.path.join(MSVC_ROOT, "lib", "x64"),
        os.path.join(SDK_ROOT, "lib", "10.0.26100.0", "ucrt", "x64"),
        os.path.join(SDK_ROOT, "lib", "10.0.26100.0", "um", "x64"),
    ]
    os.environ["LIB"] = ";".join(lib_paths)

    print(f"PATH includes: {os.environ['PATH'][:200]}...")
    print(f"CUDA_HOME: {os.environ['CUDA_HOME']}")
    print(f"INCLUDE: {os.environ['INCLUDE'][:200]}...")

def build_extension(extension_dir, name):
    """Build a single CUDA extension"""
    print(f"\n{'='*50}")
    print(f"Building {name}...")
    print(f"{'='*50}")

    orig_dir = os.getcwd()
    os.chdir(extension_dir)

    # Clean previous build
    for d in ["build", f"{name.replace('-', '_')}.egg-info", "dist"]:
        if os.path.exists(d):
            import shutil
            shutil.rmtree(d)

    try:
        # Build and install
        result = subprocess.run(
            [sys.executable, "setup.py", "build_ext", "--inplace"],
            check=True,
            capture_output=True,
            text=True
        )
        print(result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)

        result = subprocess.run(
            [sys.executable, "setup.py", "install"],
            check=True,
            capture_output=True,
            text=True
        )
        print(result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)

        print(f"[OK] {name} built successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] {name} build failed")
        print("STDOUT:", e.stdout)
        print("STDERR:", e.stderr)
        return False
    finally:
        os.chdir(orig_dir)

def verify_imports():
    """Verify that the extensions can be imported"""
    print("\n" + "="*50)
    print("Verifying imports...")
    print("="*50)

    try:
        import simple_knn
        print("[OK] simple_knn")
    except ImportError as e:
        print(f"[FAILED] simple_knn: {e}")

    try:
        import diff_gaussian_rasterization
        print("[OK] diff_gaussian_rasterization")
    except ImportError as e:
        print(f"[FAILED] diff_gaussian_rasterization: {e}")

def main():
    project_root = r"C:\Users\jordo\dev\Gaussian_sugar"
    submodules_root = os.path.join(project_root, "submodules", "SuGaR", "gaussian_splatting", "submodules")

    print("Setting up environment...")
    setup_environment()

    # Verify cl.exe is accessible
    print("\nTesting cl.exe...")
    try:
        result = subprocess.run(["cl.exe"], capture_output=True, text=True)
        print("cl.exe found")
    except FileNotFoundError:
        print("[ERROR] cl.exe not found in PATH!")
        print("Current PATH:", os.environ["PATH"])
        sys.exit(1)

    extensions = [
        (os.path.join(submodules_root, "simple-knn"), "simple-knn"),
        (os.path.join(submodules_root, "diff-gaussian-rasterization"), "diff-gaussian-rasterization"),
    ]

    success = True
    for ext_dir, name in extensions:
        if not build_extension(ext_dir, name):
            success = False
            break

    if success:
        verify_imports()
        print("\n" + "="*50)
        print("Build complete!")
        print("="*50)
    else:
        print("\n[ERROR] Build failed")
        sys.exit(1)

if __name__ == "__main__":
    main()
