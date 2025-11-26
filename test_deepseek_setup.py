"""
Quick setup verification for DeepSeek-OCR
Checks if all dependencies are installed and can access the model
"""

import sys

# Set UTF-8 encoding for Windows console
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

print("=" * 70)
print("DeepSeek-OCR Setup Verification")
print("=" * 70)

# Check dependencies
print("\n[1/5] Checking Python packages...")
missing = []

try:
    import torch
    print(f"[OK] torch {torch.__version__}")
except ImportError:
    print("[MISSING] torch")
    missing.append("torch")

try:
    import transformers
    print(f"[OK] transformers {transformers.__version__}")
except ImportError:
    print("[MISSING] transformers")
    missing.append("transformers")

try:
    import einops
    print(f"[OK] einops")
except ImportError:
    print("[MISSING] einops")
    missing.append("einops")

try:
    import addict
    print(f"[OK] addict")
except ImportError:
    print("[MISSING] addict")
    missing.append("addict")

try:
    import easydict
    print(f"[OK] easydict")
except ImportError:
    print("[MISSING] easydict")
    missing.append("easydict")

try:
    from PIL import Image
    print(f"[OK] pillow (PIL)")
except ImportError:
    print("[MISSING] pillow")
    missing.append("pillow")

try:
    import accelerate
    print(f"[OK] accelerate")
except ImportError:
    print("[MISSING] accelerate")
    missing.append("accelerate")

if missing:
    print(f"\n[ERROR] Missing packages: {', '.join(missing)}")
    print("Install with: pip install " + " ".join(missing))
    sys.exit(1)

# Check CUDA
print("\n[2/5] Checking hardware...")
import torch
if torch.cuda.is_available():
    print(f"[OK] CUDA available")
    print(f"  Device: {torch.cuda.get_device_name(0)}")
    print(f"  CUDA version: {torch.version.cuda}")
else:
    print("[INFO] CUDA not available - will use CPU (slower)")

# Check dataset
print("\n[3/5] Checking dataset...")
from pathlib import Path
image_dir = Path("dataset/Images")
if image_dir.exists():
    images = list(image_dir.glob("*.jpg"))
    print(f"[OK] Found {len(images)} images in dataset/Images/")
    if images:
        print(f"  Sample: {images[0].name}")
else:
    print("[ERROR] dataset/Images/ directory not found")
    sys.exit(1)

# Check HuggingFace access
print("\n[4/5] Checking HuggingFace access...")
try:
    from huggingface_hub import HfApi
    api = HfApi()
    model_info = api.model_info("deepseek-ai/DeepSeek-OCR")
    print(f"[OK] Can access DeepSeek-OCR model")
    print(f"  Model ID: {model_info.model_id}")
    print(f"  Model size: ~2-3 GB (will download on first use)")
except Exception as e:
    print(f"[WARNING] Cannot verify model access: {e}")
    print("  This is OK - model will download when first used")

# Summary
print("\n[5/5] Setup Summary")
print("=" * 70)
print("[OK] All required packages are installed")
print("[OK] Dataset directory found")
print("\nNext steps:")
print("1. Run: python deepseek_ocr_test.py")
print("2. The model will download automatically on first run (~2-3 GB)")
print("3. Processing will start with 3 sample images")
print("\nNote: First run may take 10-15 minutes (model download + processing)")
print("=" * 70)

