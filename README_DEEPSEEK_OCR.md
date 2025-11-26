# DeepSeek-OCR Integration Guide

This guide explains how to use DeepSeek-OCR with the Spanish Notary Collection dataset for text identification.

## Overview

DeepSeek-OCR is an advanced OCR model that can extract text from images, including complex historical documents. It's particularly useful for processing the 17th century Spanish notary documents in this dataset.

## Installation

### Step 1: Install Additional Dependencies

```bash
pip install einops addict easydict pillow accelerate
```

### Step 2: Optional GPU Acceleration

If you have a CUDA-compatible GPU, you can install Flash Attention for better performance:

```bash
pip install flash-attn==2.7.3 --no-build-isolation
```

**Note:** Flash Attention requires:
- CUDA 11.8 or later
- A GPU with sufficient VRAM (16GB+ recommended)
- Windows users may need Developer Mode enabled for symlinks

## Usage

### Basic Usage

Run the test script to process a few sample images:

```bash
python deepseek_ocr_test.py
```

This will:
1. Check dependencies
2. Download the DeepSeek-OCR model (~2-3 GB on first run)
3. Process 3 sample images from `dataset/Images/`
4. Save extracted text to `dataset/OCR_Results/`

### Processing All Images

To process all images, modify the `sample_size` variable in `deepseek_ocr_test.py`:

```python
# Change this line:
sample_size = min(3, len(image_files))

# To:
sample_size = len(image_files)
```

## Model Information

- **Model Name:** `deepseek-ai/DeepSeek-OCR`
- **Model Size:** ~2-3 GB
- **First Download:** The model will be downloaded automatically on first use
- **Storage:** Models are cached in `~/.cache/huggingface/hub/`

## Output Format

The script generates:
- **Text files:** `{image_name}_ocr.txt` - Extracted text in markdown format
- **Summary:** `ocr_summary.json` - Processing statistics and results

## Performance

- **CPU Mode:** Works but slower (~30-60 seconds per image)
- **GPU Mode:** Much faster (~5-10 seconds per image)
- **Memory:** Requires ~4-8 GB RAM for CPU, 16GB+ VRAM for GPU

## Troubleshooting

### Model Download Issues
- Ensure stable internet connection
- Check available disk space (need ~5GB free)
- Model downloads to: `C:\Users\<username>\.cache\huggingface\hub\`

### CUDA/GPU Issues
- Verify CUDA installation: `python -c "import torch; print(torch.cuda.is_available())"`
- If GPU not available, script will automatically use CPU
- Flash Attention installation may fail on Windows - this is optional

### Memory Issues
- Process fewer images at a time
- Close other applications
- Use CPU mode if GPU runs out of memory

## Integration with Existing Dataset

The extracted OCR text can be:
1. Compared with existing transcriptions in `dataset/Labeled Data.json`
2. Used to validate or improve existing transcriptions
3. Processed further with the BERT models for classification

## Example Output

After running the script, you'll find:
```
dataset/OCR_Results/
├── 100_ocr.txt
├── 101_ocr.txt
├── 102_ocr.txt
└── ocr_summary.json
```

Each text file contains the extracted text in markdown format, preserving document structure.

## Next Steps

1. Review extracted text for accuracy
2. Compare with ground truth in `Labeled Data.json`
3. Use extracted text for further NLP tasks (classification, MLM, etc.)

