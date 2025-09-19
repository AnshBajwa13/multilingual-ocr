#!/usr/bin/env python3
"""
Lightning-fast Mozhi dataset extraction script
Optimized for speed with parallel processing and minimal I/O
"""

import os
import zipfile
import shutil
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple
import threading

class FastZipExtractor:
    def __init__(self):
        self.downloads_dir = Path.home() / "Downloads"
        self.dataset_dir = Path("../data/datasets/mozhi").resolve()
        self.progress_lock = threading.Lock()
        self.extracted_count = 0
        self.total_files = 0
        
    def setup_directories(self):
        """Create dataset directory structure"""
        print("🏗️  Setting up directory structure...")
        
        # Create main directories
        for split in ['train', 'val', 'test']:
            split_dir = self.dataset_dir / split
            images_dir = split_dir / 'images'
            images_dir.mkdir(parents=True, exist_ok=True)
            
        print(f"✅ Directories created at: {self.dataset_dir}")
        
    def find_zip_files(self) -> Dict[str, Path]:
        """Find and map zip files to dataset splits"""
        zip_mapping = {}
        
        # Look for the zip files
        for file in self.downloads_dir.glob("*.zip"):
            filename = file.name.lower()
            if "train" in filename:
                zip_mapping['train'] = file
            elif "val" in filename:
                zip_mapping['val'] = file  
            elif "test" in filename:
                zip_mapping['test'] = file
                
        print(f"📁 Found zip files: {list(zip_mapping.keys())}")
        return zip_mapping
        
    def extract_single_zip(self, split: str, zip_path: Path) -> Tuple[str, int, float]:
        """Extract a single zip file with progress tracking"""
        start_time = time.time()
        target_dir = self.dataset_dir / split
        
        print(f"🚀 Extracting {split}.zip...")
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            file_list = zip_ref.namelist()
            total_files = len(file_list)
            
            # Update global total
            with self.progress_lock:
                self.total_files += total_files
            
            # Extract with progress
            for i, file_info in enumerate(file_list, 1):
                zip_ref.extract(file_info, target_dir)
                
                # Update progress every 1000 files
                if i % 1000 == 0:
                    with self.progress_lock:
                        self.extracted_count += 1000
                        progress = (self.extracted_count / self.total_files) * 100
                        print(f"⚡ Progress: {progress:.1f}% - {split}: {i}/{total_files}")
        
        extraction_time = time.time() - start_time
        return split, total_files, extraction_time
        
    def organize_extracted_files(self):
        """Organize extracted files into proper structure"""
        print("📋 Organizing extracted files...")
        
        for split in ['train', 'val', 'test']:
            split_dir = self.dataset_dir / split
            
            # Move images folder if it's nested
            for item in split_dir.iterdir():
                if item.is_dir() and item.name != 'images':
                    # Check if there's an images folder inside
                    images_folder = item / 'images'
                    if images_folder.exists():
                        # Move images to correct location
                        target_images = split_dir / 'images'
                        if target_images.exists():
                            shutil.rmtree(target_images)
                        shutil.move(str(images_folder), str(target_images))
                    
                    # Move txt files to split directory
                    for txt_file in item.glob('*.txt'):
                        shutil.move(str(txt_file), str(split_dir / txt_file.name))
                    
                    # Remove empty directory
                    if item.exists():
                        shutil.rmtree(item, ignore_errors=True)
        
        print("✅ Files organized successfully!")
        
    def validate_extraction(self) -> Dict[str, Dict[str, int]]:
        """Validate extracted dataset structure and counts"""
        print("🔍 Validating extraction...")
        
        expected_counts = {
            'train': {'images': 79931, 'txt_files': 2},  # train_gt.txt, vocabulary.txt
            'val': {'images': 10036, 'txt_files': 1},    # val_gt.txt
            'test': {'images': 10038, 'txt_files': 1}    # test_gt.txt
        }
        
        results = {}
        
        for split in ['train', 'val', 'test']:
            split_dir = self.dataset_dir / split
            images_dir = split_dir / 'images'
            
            # Count images
            image_count = len(list(images_dir.glob('*'))) if images_dir.exists() else 0
            
            # Count txt files
            txt_count = len(list(split_dir.glob('*.txt')))
            
            results[split] = {
                'images': image_count,
                'txt_files': txt_count,
                'expected_images': expected_counts[split]['images'],
                'expected_txt': expected_counts[split]['txt_files'],
                'valid': (image_count == expected_counts[split]['images'] and 
                         txt_count == expected_counts[split]['txt_files'])
            }
            
            status = "✅" if results[split]['valid'] else "❌"
            print(f"{status} {split}: {image_count}/{expected_counts[split]['images']} images, "
                  f"{txt_count}/{expected_counts[split]['txt_files']} txt files")
        
        return results
        
    def extract_all(self):
        """Main extraction function with parallel processing"""
        start_time = time.time()
        
        print("🚀 Starting lightning-fast Mozhi dataset extraction...")
        print("=" * 60)
        
        # Setup
        self.setup_directories()
        zip_files = self.find_zip_files()
        
        if len(zip_files) != 3:
            print(f"❌ Error: Expected 3 zip files, found {len(zip_files)}")
            print("Required: train(3).zip, val(2).zip, test(2).zip")
            return False
        
        # Extract in parallel for maximum speed
        print("⚡ Starting parallel extraction...")
        
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {
                executor.submit(self.extract_single_zip, split, zip_path): split
                for split, zip_path in zip_files.items()
            }
            
            extraction_results = {}
            for future in as_completed(futures):
                split, file_count, duration = future.result()
                extraction_results[split] = {'files': file_count, 'time': duration}
                print(f"✅ {split} extraction completed: {file_count} files in {duration:.2f}s")
        
        # Organize files
        self.organize_extracted_files()
        
        # Validate
        validation_results = self.validate_extraction()
        
        # Summary
        total_time = time.time() - start_time
        total_files = sum(r['files'] for r in extraction_results.values())
        
        print("=" * 60)
        print("🎉 EXTRACTION COMPLETE!")
        print(f"📊 Total files extracted: {total_files:,}")
        print(f"⏱️  Total time: {total_time:.2f} seconds")
        print(f"🚀 Speed: {total_files/total_time:.0f} files/second")
        
        all_valid = all(r['valid'] for r in validation_results.values())
        if all_valid:
            print("✅ All validations passed - Ready for training!")
            return True
        else:
            print("❌ Validation failed - Check file counts")
            return False

def main():
    """Main function"""
    extractor = FastZipExtractor()
    success = extractor.extract_all()
    
    if success:
        print("\n🚀 NEXT STEPS:")
        print("1. ✅ Dataset extracted and validated")
        print("2. 🔥 Ready to start Punjabi CRNN training")
        print("3. 📊 Expected training time: ~15 hours")
        print("4. 🎯 Target accuracy: 82%+ for Punjabi")
        
        # Show dataset structure
        print("\n📁 Dataset structure:")
        mozhi_dir = Path("../data/datasets/mozhi").resolve()
        for split in ['train', 'val', 'test']:
            split_dir = mozhi_dir / split
            if split_dir.exists():
                print(f"   {split}/")
                print(f"     images/ ({len(list((split_dir/'images').glob('*')))} files)")
                for txt_file in split_dir.glob('*.txt'):
                    print(f"     {txt_file.name}")
    else:
        print("\n❌ Extraction failed. Please check zip files and try again.")

if __name__ == "__main__":
    main()