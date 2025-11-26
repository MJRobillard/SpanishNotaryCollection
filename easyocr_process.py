"""
EasyOCR Processing Script for Spanish Notary Collection
Processes images from the dataset to extract text using EasyOCR
"""

import os
import json
import sys
from pathlib import Path
from PIL import Image
import easyocr

# Set UTF-8 encoding for Windows console
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

print("=" * 70)
print("EasyOCR Processing for Spanish Notary Collection")
print("=" * 70)

# Check EasyOCR
print("\n[1/4] Checking EasyOCR...")
try:
    print("[OK] EasyOCR imported successfully")
except ImportError:
    print("[ERROR] EasyOCR not found. Install with: pip install easyocr")
    sys.exit(1)

# Setup paths
print("\n[2/4] Setting up paths...")
image_dir = Path("dataset/Images")
output_dir = Path("dataset/EasyOCR_Results")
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

# Initialize EasyOCR reader
print("\n[3/4] Initializing EasyOCR reader...")
print("  This will download language models on first run (~100-200 MB)")
print("  Languages: Spanish (es) and English (en)")
try:
    # Initialize with Spanish and English support
    reader = easyocr.Reader(['es', 'en'], gpu=False)  # CPU mode
    print("[OK] EasyOCR reader initialized (CPU mode)")
except Exception as e:
    print(f"[ERROR] Failed to initialize EasyOCR: {e}")
    sys.exit(1)

# Process images
print("\n[4/4] Processing images with EasyOCR...")
print(f"  Output directory: {output_dir}")
print(f"  Processing {len(image_files)} images...\n")

results = []
processed = 0
failed = 0

# Process a few sample images first (for testing)
sample_size = min(5, len(image_files))
print(f"[INFO] Processing {sample_size} sample images first (for testing)...\n")

for i, image_path in enumerate(image_files[:sample_size]):
    try:
        image_name = image_path.stem
        print(f"[{i+1}/{sample_size}] Processing {image_path.name}...")
        
        # Check if image exists and is valid
        try:
            img = Image.open(image_path)
            print(f"  Image size: {img.size}")
        except Exception as e:
            print(f"  [ERROR] Cannot open image: {e}")
            failed += 1
            continue
        
        # Run OCR
        try:
            print("  Running OCR...")
            # EasyOCR returns a list of (bbox, text, confidence)
            ocr_results = reader.readtext(str(image_path))
            
            # Extract text and combine
            extracted_texts = []
            confidences = []
            
            for (bbox, text, confidence) in ocr_results:
                extracted_texts.append(text)
                confidences.append(confidence)
            
            # Combine all text
            extracted_text = " ".join(extracted_texts)
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
            
            # Save results
            output_text_file = output_dir / f"{image_name}_ocr.txt"
            with open(output_text_file, 'w', encoding='utf-8') as f:
                f.write(extracted_text)
            
            # Save detailed results (with bounding boxes and confidence)
            output_json_file = output_dir / f"{image_name}_ocr_details.json"
            detailed_results = []
            for (bbox, text, confidence) in ocr_results:
                # Convert numpy arrays to lists for JSON serialization
                bbox_list = [[float(point[0]), float(point[1])] for point in bbox]
                detailed_results.append({
                    'bbox': bbox_list,
                    'text': text,
                    'confidence': float(confidence)
                })
            with open(output_json_file, 'w', encoding='utf-8') as f:
                json.dump(detailed_results, f, indent=2, ensure_ascii=False)
            
            print(f"  [OK] Text extracted and saved")
            print(f"  Detected {len(ocr_results)} text regions")
            print(f"  Average confidence: {avg_confidence:.2%}")
            print(f"  Extracted text length: {len(extracted_text)} characters")
            if len(extracted_text) > 0:
                preview = extracted_text[:150].replace('\n', ' ')
                print(f"  Preview: {preview}...")
            
            # Store result info
            results.append({
                'image': image_name,
                'status': 'success',
                'text_length': len(extracted_text),
                'num_regions': len(ocr_results),
                'avg_confidence': float(avg_confidence),
                'output_file': str(output_text_file),
                'details_file': str(output_json_file)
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
    'ocr_engine': 'EasyOCR',
    'languages': ['es', 'en'],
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
print("\nOutput files:")
print("  - {image_name}_ocr.txt - Extracted text")
print("  - {image_name}_ocr_details.json - Detailed results with bounding boxes")
print("\nNext steps:")
print("1. Review the extracted text files in dataset/EasyOCR_Results/")
print("2. Compare with existing transcriptions in dataset/Labeled Data.json")
print("3. Process remaining images by modifying sample_size in the script")
print("=" * 70)

