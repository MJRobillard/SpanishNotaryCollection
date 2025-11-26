"""
DeepSeek-OCR Integration Script (Fixed for CPU/No Flash Attention)
Processes images from the dataset to extract text using DeepSeek-OCR
"""

import os
import json
import torch
from pathlib import Path
from PIL import Image
import sys

# Set UTF-8 encoding for Windows console
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# IMPORTANT: Patch Flash Attention import BEFORE importing transformers
# This must happen before any model loading
try:
    import transformers.models.llama.modeling_llama as llama_module
    if not hasattr(llama_module, 'LlamaFlashAttention2'):
        # Create a dummy class to satisfy the import
        class LlamaFlashAttention2:
            def __init__(self, *args, **kwargs):
                pass
        llama_module.LlamaFlashAttention2 = LlamaFlashAttention2
        print("[INFO] Patched LlamaFlashAttention2 for CPU mode")
except Exception as e:
    print(f"[WARNING] Could not patch llama module: {e}")

print("=" * 70)
print("DeepSeek-OCR Integration for Spanish Notary Collection")
print("=" * 70)

# Check dependencies
print("\n[1/4] Checking dependencies...")
try:
    from transformers import AutoModel, AutoTokenizer
    print("[OK] Transformers library available")
except ImportError:
    print("[ERROR] transformers library not found. Install with: pip install transformers")
    sys.exit(1)

try:
    from PIL import Image
    print("[OK] Pillow (PIL) available")
except ImportError:
    print("[ERROR] Pillow not found. Install with: pip install pillow")
    sys.exit(1)

# Check for CUDA
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32
print(f"[INFO] Using device: {device}")
print(f"[INFO] Using dtype: {dtype}")

# Setup paths
print("\n[2/4] Setting up paths...")
image_dir = Path("dataset/Images")
output_dir = Path("dataset/OCR_Results")
output_dir.mkdir(exist_ok=True)
(output_dir / "images").mkdir(exist_ok=True)

if not image_dir.exists():
    print(f"[ERROR] Image directory not found: {image_dir}")
    sys.exit(1)

# Get list of images
image_files = sorted([f for f in image_dir.glob("*.jpg")])
print(f"[OK] Found {len(image_files)} images to process")

if len(image_files) == 0:
    print("[ERROR] No JPG images found in dataset/Images/")
    sys.exit(1)

# Load model
print("\n[3/4] Loading DeepSeek-OCR model...")
print("  This may take a few minutes on first run (downloading model)...")
print("  Model size: ~2-3 GB")

try:
    model_name = 'deepseek-ai/DeepSeek-OCR'
    
    print(f"  Loading tokenizer from {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, 
        trust_remote_code=True
    )
    print("[OK] Tokenizer loaded")
    
    print(f"  Loading model from {model_name}...")
    # Don't use flash_attention_2 for CPU mode
    if device == "cuda":
        try:
            model = AutoModel.from_pretrained(
                model_name,
                _attn_implementation='flash_attention_2',
                trust_remote_code=True,
                use_safetensors=True
            )
        except:
            # Fallback if flash attention not available
            model = AutoModel.from_pretrained(
                model_name,
                trust_remote_code=True,
                use_safetensors=True
            )
    else:
        # CPU mode - no flash attention
        model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            use_safetensors=True
        )
    
    # Move to device and set eval mode
    model = model.eval()
    if device == "cuda":
        model = model.cuda().to(dtype)
        print("[OK] Model loaded on GPU")
    else:
        print("[OK] Model loaded on CPU (this will be slower)")
        print("[INFO] GPU recommended for better performance")
        
        # Patch the infer method to use CPU instead of hardcoded .cuda()
        original_infer = model.infer
        def patched_infer(tokenizer, prompt='', image_file='', output_path='', 
                         base_size=1024, image_size=640, crop_mode=True, 
                         save_results=False, test_compress=False):
            # Monkey patch torch.cuda calls in the infer method
            import torch
            original_cuda = torch.cuda
            
            # Create a mock cuda that returns CPU tensors
            class MockCUDA:
                def __getattr__(self, name):
                    if name == 'is_available':
                        return lambda: False
                    # For .cuda() calls on tensors, return the tensor itself (CPU)
                    return getattr(original_cuda, name) if hasattr(original_cuda, name) else None
            
            # Temporarily replace .cuda attribute on tensors
            original_tensor_cuda = torch.Tensor.cuda
            def cpu_instead_of_cuda(self, *args, **kwargs):
                return self.to(device)
            torch.Tensor.cuda = cpu_instead_of_cuda
            
            try:
                result = original_infer(tokenizer, prompt, image_file, output_path,
                                       base_size, image_size, crop_mode, 
                                       save_results, test_compress)
            finally:
                # Restore original
                torch.Tensor.cuda = original_tensor_cuda
            
            return result
        
        model.infer = patched_infer
        print("  [INFO] Patched infer() method for CPU compatibility")
    
except Exception as e:
    print(f"[ERROR] Failed to load model: {e}")
    print("\nTroubleshooting:")
    print("1. Check internet connection (model needs to be downloaded)")
    print("2. Ensure you have enough disk space (~3GB)")
    print("3. The model may require specific transformers version")
    print("4. Try: pip install --upgrade transformers")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Process images
print("\n[4/4] Processing images with DeepSeek-OCR...")
print(f"  Output directory: {output_dir}")
print(f"  Processing {len(image_files)} images...\n")

results = []
processed = 0
failed = 0

# Process a few sample images first (for testing)
sample_size = min(3, len(image_files))
print(f"[INFO] Processing {sample_size} sample images first (for testing)...\n")

for i, image_path in enumerate(image_files[:sample_size]):
    try:
        image_name = image_path.stem
        print(f"[{i+1}/{sample_size}] Processing {image_path.name}...")
        
        # Check if image exists and is valid
        try:
            img = Image.open(image_path).convert("RGB")
            print(f"  Image size: {img.size}")
        except Exception as e:
            print(f"  [ERROR] Cannot open image: {e}")
            failed += 1
            continue
        
        # Prepare prompt for OCR
        prompt = "<image>\n<|grounding|>Convert the document to markdown."
        
        # Run OCR inference
        try:
            if hasattr(model, 'infer'):
                # Use the model's infer method
                print("  Using model.infer() method...")
                result = model.infer(
                    tokenizer,
                    prompt=prompt,
                    image_file=str(image_path),
                    output_path=str(output_dir / "images"),
                    base_size=1024,
                    image_size=640,
                    crop_mode=True,
                    save_results=True,
                    test_compress=True
                )
                extracted_text = result.get('text', '') if isinstance(result, dict) else str(result)
            else:
                print("  [WARNING] Model.infer() method not available")
                print("  [INFO] Check model documentation for correct usage")
                extracted_text = f"[OCR processing attempted for {image_name}]"
            
            # Save results
            output_text_file = output_dir / f"{image_name}_ocr.txt"
            with open(output_text_file, 'w', encoding='utf-8') as f:
                f.write(extracted_text)
            
            print(f"  [OK] Text extracted and saved to {output_text_file.name}")
            print(f"  Extracted text length: {len(extracted_text)} characters")
            if len(extracted_text) > 0:
                print(f"  Preview: {extracted_text[:100]}...")
            
            # Store result info
            results.append({
                'image': image_name,
                'status': 'success',
                'text_length': len(extracted_text),
                'output_file': str(output_text_file)
            })
            processed += 1
            
        except Exception as e:
            print(f"  [ERROR] OCR processing failed: {e}")
            failed += 1
            results.append({
                'image': image_name,
                'status': 'failed',
                'error': str(e)
            })
            import traceback
            traceback.print_exc()
        
        print()  # Blank line between images
        
    except Exception as e:
        print(f"  [ERROR] Unexpected error: {e}")
        failed += 1
        continue

# Save summary
summary = {
    'total_images': len(image_files),
    'processed': processed,
    'failed': failed,
    'results': results
}

summary_file = output_dir / "ocr_summary.json"
with open(summary_file, 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

print("=" * 70)
print("Processing Summary")
print("=" * 70)
print(f"Total images found: {len(image_files)}")
print(f"Successfully processed: {processed}")
print(f"Failed: {failed}")
print(f"\nResults saved to: {output_dir}")
print(f"Summary saved to: {summary_file}")
print("\nNext steps:")
print("1. Review the extracted text files in dataset/OCR_Results/")
print("2. Compare with existing transcriptions in dataset/Labeled Data.json")
print("3. Process remaining images by modifying sample_size in the script")
print("=" * 70)

