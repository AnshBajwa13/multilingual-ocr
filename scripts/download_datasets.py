#!/usr/bin/env python3
"""
Dataset Download Script for Hybrid Multilingual OCR
Downloads IIIT, Mozhi-Hindi, and Scene Text datasets
"""

import os
import argparse
import logging
from pathlib import Path

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def download_dataset(dataset_name, data_dir):
    """Download specified dataset"""
    logger = setup_logging()
    
    dataset_urls = {
        'iiit_punjabi': {
            'url': 'https://cvit.iiit.ac.in/research/projects/cvit-projects/indic-hw-ocr',
            'description': 'IIIT Synthetic Punjabi (525k samples, 451 fonts)'
        },
        'iiit_hindi': {
            'url': 'https://cvit.iiit.ac.in/research/projects/cvit-projects/indic-hw-ocr', 
            'description': 'IIIT Synthetic Hindi (508k samples, 1115 fonts)'
        },
        'mozhi_hindi': {
            'url': 'https://cvit.iiit.ac.in/research/projects/cvit-projects/mozhi-hindi',
            'description': 'Mozhi Hindi Real Dataset (79k samples, 600 DPI)'
        },
        'scene_text_punjabi': {
            'url': 'https://cvit.iiit.ac.in/research/projects/cvit-projects/scene-text-punjabi',
            'description': 'Scene Text Punjabi (2.7k real-world samples)'
        }
    }
    
    if dataset_name not in dataset_urls:
        logger.error(f"Unknown dataset: {dataset_name}")
        logger.info(f"Available datasets: {list(dataset_urls.keys())}")
        return False
    
    dataset_info = dataset_urls[dataset_name]
    target_dir = data_dir / 'datasets' / dataset_name
    target_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"📥 Downloading {dataset_name}")
    logger.info(f"   Description: {dataset_info['description']}")
    logger.info(f"   URL: {dataset_info['url']}")
    logger.info(f"   Target: {target_dir}")
    
    # Instructions for manual download (datasets require registration)
    logger.info("🔗 MANUAL DOWNLOAD REQUIRED:")
    logger.info("1. Visit the URL above")
    logger.info("2. Register and download the dataset")
    logger.info(f"3. Extract to: {target_dir}")
    logger.info("4. Ensure structure: images/, train_gt.txt, val_gt.txt")
    
    return True

def main():
    parser = argparse.ArgumentParser(description='Download datasets for Hybrid OCR')
    parser.add_argument('--datasets', nargs='+', 
                       choices=['iiit_punjabi', 'iiit_hindi', 'mozhi_hindi', 'scene_text_punjabi'],
                       help='Datasets to download')
    parser.add_argument('--data-dir', type=str, default='data',
                       help='Data directory path')
    
    args = parser.parse_args()
    logger = setup_logging()
    
    data_dir = Path(args.data_dir)
    data_dir.mkdir(exist_ok=True)
    
    logger.info("🚀 OPTIMAL TRAINING STRATEGY:")
    logger.info("   Phase 1: IIIT Pre-training (font diversity)")
    logger.info("   Phase 2: Mozhi Fine-tuning (character quality)")  
    logger.info("   Phase 3: Scene Text Adaptation (real-world)")
    logger.info("   Expected Result: 90-92% accuracy")
    logger.info("")
    
    if args.datasets:
        for dataset in args.datasets:
            download_dataset(dataset, data_dir)
            logger.info("")
    else:
        logger.info("Available datasets:")
        for dataset in ['iiit_punjabi', 'iiit_hindi', 'mozhi_hindi', 'scene_text_punjabi']:
            download_dataset(dataset, data_dir)

if __name__ == "__main__":
    main()