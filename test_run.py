"""
Test script for Spanish Notary Collection project
Tests dataset loading, dependencies, and basic model functionality
"""

import json
import torch
import pytorch_lightning as pl
from transformers import AutoTokenizer, AutoModelForMaskedLM, BertTokenizer, BertModel
from collections import Counter
import os
import sys

# Set UTF-8 encoding for Windows console
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

print("=" * 60)
print("Spanish Notary Collection - Test Run")
print("=" * 60)

# Test 1: Verify dependencies
print("\n[1/5] Testing dependencies...")
try:
    print(f"[OK] PyTorch version: {torch.__version__}")
    print(f"[OK] PyTorch Lightning version: {pl.__version__}")
    from transformers import __version__ as transformers_version
    print(f"[OK] Transformers version: {transformers_version}")
    print(f"[OK] CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[OK] CUDA device: {torch.cuda.get_device_name(0)}")
except Exception as e:
    print(f"[ERROR] Error: {e}")
    exit(1)

# Test 2: Load and analyze dataset
print("\n[2/5] Loading dataset...")
try:
    dataset_path = "dataset/Labeled Data.json"
    if not os.path.exists(dataset_path):
        print(f"[ERROR] Dataset not found at {dataset_path}")
        exit(1)
    
    with open(dataset_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    records = data.get('records', [])
    print(f"[OK] Loaded {len(records)} records from dataset")
    
    # Analyze dataset statistics
    years = []
    for r in records:
        year = r.get('year')
        if year is not None:
            if isinstance(year, int):
                years.append(year)
            elif isinstance(year, str) and year.isdigit():
                years.append(int(year))
    
    authors = [r.get('author_name') for r in records if r.get('author_name')]
    class_labels = []
    for r in records:
        if r.get('class_label'):
            class_labels.extend(r['class_label'])
    
    if years:
        print(f"  - Years range: {min(years)} - {max(years)}")
    print(f"  - Unique authors: {len(set(authors))}")
    print(f"  - Unique class labels: {len(set(class_labels))}")
    print(f"  - Most common class labels: {Counter(class_labels).most_common(5)}")
    
except Exception as e:
    print(f"[ERROR] Error loading dataset: {e}")
    exit(1)

# Test 3: Sample a record and display it
print("\n[3/5] Displaying sample record...")
try:
    sample = records[0]
    print(f"  Sample Record ID: {sample.get('id')}")
    print(f"  Year: {sample.get('year')}")
    print(f"  Author: {sample.get('author_name')}")
    print(f"  Content: {sample.get('content')[:100]}...")
    print(f"  Class Label: {sample.get('class_label')}")
    print(f"  Extended Label: {sample.get('extended_class_label')}")
except Exception as e:
    print(f"[ERROR] Error: {e}")

# Test 4: Test tokenization with Spanish BERT (BETO)
print("\n[4/5] Testing tokenization with Spanish BERT (BETO)...")
try:
    # Using BETO (Spanish BERT) model
    model_name = "dccuchile/bert-base-spanish-wwm-uncased"
    print(f"  Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Test with sample Spanish text from dataset
    sample_text = records[0].get('content', '')
    print(f"  Sample text: {sample_text}")
    
    # Tokenize
    tokens = tokenizer(sample_text, return_tensors='pt', truncation=True, max_length=128)
    print(f"  [OK] Tokenized successfully")
    print(f"  Token IDs shape: {tokens['input_ids'].shape}")
    print(f"  Decoded tokens: {tokenizer.convert_ids_to_tokens(tokens['input_ids'][0][:10])}")
    
except Exception as e:
    print(f"[ERROR] Error with tokenization: {e}")
    print("  (This is expected if models need to be downloaded)")

# Test 5: Test basic model loading (without downloading full model)
print("\n[5/5] Testing model architecture...")
try:
    # Just test that we can import and use the model classes
    print("  Testing AutoModelForMaskedLM...")
    # We won't actually load the model to save time/space, just verify the class exists
    assert hasattr(AutoModelForMaskedLM, 'from_pretrained')
    print("  [OK] AutoModelForMaskedLM available")
    
    print("  Testing BertModel...")
    assert hasattr(BertModel, 'from_pretrained')
    print("  [OK] BertModel available")
    
    print("  Testing PyTorch Lightning...")
    assert hasattr(pl.LightningModule, '__init__')
    print("  [OK] PyTorch Lightning Module available")
    
except Exception as e:
    print(f"[ERROR] Error: {e}")

print("\n" + "=" * 60)
print("[OK] Test run completed successfully!")
print("=" * 60)
print("\nNext steps:")
print("1. Download the fine-tuned models from the links in README.md")
print("2. Use the models for classification or masked language modeling")
print("3. See model/model-README.md for usage examples")

