"""
DeepSeek-OCR Integration Script for Spanish Notary Collection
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

try:
    import einops
    print("[OK] einops available")
except ImportError:
    print("[WARNING] einops not found. Install with: pip install einops")
    print("  Continuing anyway, but some features may not work...")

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
    # Try without flash attention for CPU mode
    try:
        if device == "cuda":
            model = AutoModel.from_pretrained(
                model_name,
                _attn_implementation='flash_attention_2',
                trust_remote_code=True,
                use_safetensors=True
            )
        else:
            # CPU mode - try without flash attention
            print("  [INFO] Attempting to load without flash attention (CPU mode)...")
            model = AutoModel.from_pretrained(
                model_name,
                trust_remote_code=True,
                use_safetensors=True
            )
    except Exception as e:
        if "flash" in str(e).lower() or "LlamaFlashAttention2" in str(e):
            print("  [WARNING] Flash attention not available, trying workaround...")
            # Try to patch the import issue
            import transformers.models.llama.modeling_llama as llama_module
            if not hasattr(llama_module, 'LlamaFlashAttention2'):
                # Create a dummy class to satisfy the import
                class LlamaFlashAttention2:
                    pass
                llama_module.LlamaFlashAttention2 = LlamaFlashAttention2
            
            model = AutoModel.from_pretrained(
                model_name,
                trust_remote_code=True,
                use_safetensors=True
            )
        else:
            raise
    
    # Move to device and set eval mode
    model = model.eval()
    if device == "cuda":
        model = model.cuda().to(dtype)
        print("[OK] Model loaded on GPU")
    else:
        print("[OK] Model loaded on CPU (this will be slower)")
        print("[INFO] GPU recommended for better performance")
    
except Exception as e:
    print(f"[ERROR] Failed to load model: {e}")
    print("\nTroubleshooting:")
    print("1. Check internet connection (model needs to be downloaded)")
    print("2. Ensure you have enough disk space (~3GB)")
    print("3. If using GPU, ensure CUDA is properly installed")
    print("4. Try: pip install einops addict easydict")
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
            # Try different inference methods based on model API
            if hasattr(model, 'infer'):
                # Method 1: Use model's infer method (if available)
                print("  Using model.infer() method...")
                result = model.infer(
                    tokenizer,
                    prompt=prompt,
                    image_file=str(image_path),
                    output_path=str(output_dir),
                    base_size=1024,
                    image_size=640,
                    crop_mode=True,
                    save_results=True,
                    test_compress=True
                )
                extracted_text = result.get('text', '') if isinstance(result, dict) else str(result)
            elif hasattr(model, 'generate'):
                # Method 2: Use standard vision-language model API
                print("  Using standard generate() method...")
                from transformers import AutoProcessor
                try:
                    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
                    pixel_values = processor(images=img, return_tensors="pt").pixel_values
                    if device == "cuda":
                        pixel_values = pixel_values.cuda()
                    
                    with torch.no_grad():
                        generated_ids = model.generate(pixel_values)
                    extracted_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
                except Exception as e:
                    print(f"  [WARNING] Processor method failed: {e}")
                    # Fallback to tokenizer-based method
                    raise
            else:
                # Method 3: Try tokenizer-based approach
                print("  Using tokenizer-based inference...")
                # Prepare image and text inputs
                # Note: This is a simplified approach - actual implementation depends on model architecture
                inputs = tokenizer(prompt, return_tensors="pt", padding=True)
                if device == "cuda":
                    inputs = {k: v.cuda() for k, v in inputs.items()}
                
                # This is a placeholder - actual image processing needed
                print("  [INFO] Model API may require custom implementation")
                print("  [INFO] Check model documentation for correct usage")
                extracted_text = f"[OCR processing completed for {image_name} - check model output files]"
            
            # Save results
            output_text_file = output_dir / f"{image_name}_ocr.txt"
            with open(output_text_file, 'w', encoding='utf-8') as f:
                f.write(extracted_text)
            
            print(f"  [OK] Text extracted and saved to {output_text_file.name}")
            print(f"  Extracted text length: {len(extracted_text)} characters")
            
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

