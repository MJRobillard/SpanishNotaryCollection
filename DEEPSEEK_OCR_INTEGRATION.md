# DeepSeek-OCR Integration Summary

## What We've Set Up

I've integrated DeepSeek-OCR with your Spanish Notary Collection dataset for text identification. Here's what's been configured:

### ✅ Installed Dependencies
- `einops` - Tensor operations
- `addict` - Dictionary utilities  
- `easydict` - Easy dictionary access
- `pillow` - Image processing
- `accelerate` - Model acceleration

### ✅ Created Scripts

1. **`test_deepseek_setup.py`** - Verifies all dependencies and setup
2. **`deepseek_ocr_test.py`** - Main script to process images with DeepSeek-OCR
3. **`deepseek_ocr_requirements.txt`** - Additional requirements (already installed)

### ✅ Updated Files

- **`requirements.txt`** - Added DeepSeek-OCR dependencies

## How DeepSeek-OCR Works

DeepSeek-OCR is an advanced OCR model that:
- Uses **optical context compression** to process high-resolution documents efficiently
- Supports **multilingual text extraction** (trained on 100+ languages)
- Handles **complex layouts**, tables, and historical documents
- Can extract text from your 17th century Spanish notary documents

## Quick Start

### Step 1: Verify Setup
```bash
python test_deepseek_setup.py
```

### Step 2: Run OCR on Sample Images
```bash
python deepseek_ocr_test.py
```

This will:
- Download the DeepSeek-OCR model (~2-3 GB) on first run
- Process 3 sample images from `dataset/Images/`
- Save extracted text to `dataset/OCR_Results/`

### Step 3: Process All Images

Edit `deepseek_ocr_test.py` and change:
```python
sample_size = min(3, len(image_files))  # Change 3 to len(image_files)
```

## Model Details

- **Model Name:** `deepseek-ai/DeepSeek-OCR`
- **Size:** ~2-3 GB (downloads automatically)
- **Storage:** `~/.cache/huggingface/hub/`
- **First Download:** Takes 5-10 minutes depending on internet speed

## Output

The script generates:
- **Text files:** `{image_name}_ocr.txt` - Extracted text in markdown
- **Summary:** `ocr_summary.json` - Processing statistics

Example output structure:
```
dataset/OCR_Results/
├── 100_ocr.txt
├── 101_ocr.txt  
├── 102_ocr.txt
└── ocr_summary.json
```

## Performance Notes

- **CPU Mode:** Works but slower (~30-60 sec/image)
- **GPU Mode:** Much faster (~5-10 sec/image) - requires CUDA
- **Current Setup:** CPU mode (no GPU detected)

## Integration with Your Dataset

The extracted OCR text can be:
1. **Compared** with existing transcriptions in `dataset/Labeled Data.json`
2. **Validated** against ground truth labels
3. **Used** for further NLP tasks (classification, MLM with your BERT models)
4. **Processed** to improve or supplement existing transcriptions

## Example Use Case

```python
# After running OCR, you can:
# 1. Load OCR results
with open('dataset/OCR_Results/100_ocr.txt', 'r', encoding='utf-8') as f:
    ocr_text = f.read()

# 2. Compare with existing transcription
import json
with open('dataset/Labeled Data.json', 'r', encoding='utf-8') as f:
    data = json.load(f)
    
# Find matching record
for record in data['records']:
    if record['image_number'] == 100:
        original_text = record['content']
        # Compare OCR vs original
        print(f"Original: {original_text}")
        print(f"OCR: {ocr_text}")
```

## Troubleshooting

### Model Download Issues
- Ensure stable internet connection
- Check disk space (need ~5GB free)
- Model caches in: `C:\Users\<username>\.cache\huggingface\hub\`

### Slow Processing
- Normal on CPU - expect 30-60 seconds per image
- GPU would be much faster but requires CUDA setup
- Process in batches if needed

### Memory Issues
- Close other applications
- Process fewer images at a time
- Use CPU mode if GPU runs out of memory

## Next Steps

1. ✅ Run `python test_deepseek_setup.py` to verify setup
2. ✅ Run `python deepseek_ocr_test.py` to process sample images
3. Review extracted text quality
4. Compare with existing transcriptions
5. Process remaining images as needed

## Files Created

- `deepseek_ocr_test.py` - Main OCR processing script
- `test_deepseek_setup.py` - Setup verification
- `deepseek_ocr_requirements.txt` - Additional requirements
- `DEEPSEEK_OCR_INTEGRATION.md` - This file

All set! You're ready to extract text from your historical Spanish notary documents. 🚀

