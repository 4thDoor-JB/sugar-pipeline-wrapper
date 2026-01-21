"""Verify CUDA extensions with DLL directory handling"""
import os
import sys

# CUDA path
cuda_home = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
cuda_bin = os.path.join(cuda_home, "bin")

# Add DLL directory (Python 3.8+ on Windows)
if hasattr(os, 'add_dll_directory'):
    os.add_dll_directory(cuda_bin)
    print(f"Added DLL directory: {cuda_bin}")

# Also update PATH
os.environ["PATH"] = cuda_bin + ";" + os.environ.get("PATH", "")

def verify():
    errors = []

    # First check if torch works
    try:
        import torch
        print(f"[OK] torch {torch.__version__}")
        print(f"     CUDA available: {torch.cuda.is_available()}")
    except Exception as e:
        print(f"[WARN] torch: {e}")

    try:
        import simple_knn
        import simple_knn._C
        print("[OK] simple_knn")
    except ImportError as e:
        errors.append(f"simple_knn: {e}")
        print(f"[FAILED] simple_knn: {e}")
        # Try to get more details
        try:
            import simple_knn
            pyd_path = os.path.join(os.path.dirname(simple_knn.__file__), "_C.cp310-win_amd64.pyd")
            print(f"     PYD exists: {os.path.exists(pyd_path)}")
        except:
            pass

    try:
        import diff_gaussian_rasterization
        import diff_gaussian_rasterization._C
        print("[OK] diff_gaussian_rasterization")
    except ImportError as e:
        errors.append(f"diff_gaussian_rasterization: {e}")
        print(f"[FAILED] diff_gaussian_rasterization: {e}")

    if errors:
        print("\nSome imports failed!")
        sys.exit(1)
    else:
        print("\nAll CUDA extensions loaded successfully!")
        sys.exit(0)

if __name__ == "__main__":
    verify()
