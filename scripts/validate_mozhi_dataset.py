#!/usr/bin/env python3
"""
Quick Mozhi Dataset Validation Script
Test if the extracted dataset is properly accessible for training
"""

import os
import sys
from pathlib import Path
import random

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import Config

def validate_mozhi_dataset():
    """Validate Mozhi dataset structure and content"""
    print("🔍 Validating Mozhi Dataset for Training...")
    print("=" * 50)
    
    # Initialize config
    config = Config()
    mozhi_path = Path(config.dataset.punjabi_dataset_path)
    
    # Check if dataset exists
    if not mozhi_path.exists():
        print(f"❌ Dataset path not found: {mozhi_path}")
        return False
    
    print(f"✅ Dataset path found: {mozhi_path}")
    
    # Validate each split
    splits = ['train', 'val', 'test']
    expected_counts = {
        'train': {'images': 79931, 'txt_files': ['train_gt.txt', 'vocabulary.txt']},
        'val': {'images': 10036, 'txt_files': ['val_gt.txt']},
        'test': {'images': 10038, 'txt_files': ['test_gt.txt']}
    }
    
    for split in splits:
        print(f"\n📁 Checking {split} split...")
        split_path = mozhi_path / split
        images_path = split_path / 'images'
        
        # Check images directory
        if not images_path.exists():
            print(f"❌ Images directory missing: {images_path}")
            return False
        
        # Count images
        image_files = list(images_path.glob('*'))
        expected_count = expected_counts[split]['images']
        
        print(f"   Images: {len(image_files):,} / {expected_count:,}")
        if len(image_files) != expected_count:
            print(f"   ⚠️  Warning: Expected {expected_count}, found {len(image_files)}")
        else:
            print(f"   ✅ Image count correct")
        
        # Check text files
        for txt_file in expected_counts[split]['txt_files']:
            txt_path = split_path / txt_file
            if txt_path.exists():
                print(f"   ✅ {txt_file} found")
                
                # Show sample content for ground truth files
                if 'gt.txt' in txt_file:
                    with open(txt_path, 'r', encoding='utf-8') as f:
                        lines = f.readlines()[:3]  # First 3 lines
                    print(f"      Sample entries:")
                    for line in lines:
                        parts = line.strip().split('\t')
                        if len(parts) >= 2:
                            print(f"        {parts[0]} -> {parts[1]}")
            else:
                print(f"   ❌ {txt_file} missing")
                return False
    
    # Test vocabulary file
    print(f"\n📚 Checking vocabulary...")
    vocab_path = mozhi_path / 'train' / 'vocabulary.txt'
    if vocab_path.exists():
        with open(vocab_path, 'r', encoding='utf-8') as f:
            vocab_words = [line.strip() for line in f.readlines()]
        
        print(f"   Vocabulary size: {len(vocab_words):,} words")
        print(f"   Sample words: {', '.join(vocab_words[:5])}")
        
        if len(vocab_words) == config.dataset.punjabi_vocabulary_size:
            print(f"   ✅ Vocabulary size matches config ({config.dataset.punjabi_vocabulary_size:,})")
        else:
            print(f"   ⚠️  Config expects {config.dataset.punjabi_vocabulary_size:,}, found {len(vocab_words):,}")
    
    # Test sample images
    print(f"\n🖼️  Testing sample image access...")
    train_images = list((mozhi_path / 'train' / 'images').glob('*'))
    if train_images:
        sample_image = random.choice(train_images)
        print(f"   Sample image: {sample_image.name}")
        print(f"   Size: {sample_image.stat().st_size} bytes")
        
        # Try to get corresponding ground truth
        with open(mozhi_path / 'train' / 'train_gt.txt', 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 2 and parts[0] == sample_image.name:
                    print(f"   Ground truth: {parts[1]}")
                    break
    
    print("\n🎉 Dataset validation complete!")
    print("\n🚀 NEXT: Ready to start training with:")
    print(f"   - Training samples: {expected_counts['train']['images']:,}")
    print(f"   - Validation samples: {expected_counts['val']['images']:,}")
    print(f"   - Test samples: {expected_counts['test']['images']:,}")
    print(f"   - Vocabulary: {config.dataset.punjabi_vocabulary_size:,} unique words")
    print(f"   - Quality: 600 DPI scanned with manual annotation")
    
    return True

def main():
    """Main validation function"""
    success = validate_mozhi_dataset()
    
    if success:
        print("\n✅ Dataset is ready for training!")
        print("🔥 To start training, run:")
        print("   python train_hybrid.py")
        return 0
    else:
        print("\n❌ Dataset validation failed!")
        print("   Please check the extraction process")
        return 1

if __name__ == "__main__":
    exit(main())