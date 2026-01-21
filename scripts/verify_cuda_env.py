"""Verify CUDA extensions with proper environment"""
import os
import sys

# Add CUDA to PATH
cuda_home = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
os.environ["CUDA_HOME"] = cuda_home
os.environ["CUDA_PATH"] = cuda_home
cuda_bin = os.path.join(cuda_home, "bin")
os.environ["PATH"] = cuda_bin + ";" + os.environ.get("PATH", "")

def verify():
    errors = []

    try:
        import simple_knn
        import simple_knn._C
        print("[OK] simple_knn")
    except ImportError as e:
        errors.append(f"simple_knn: {e}")
        print(f"[FAILED] simple_knn: {e}")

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
