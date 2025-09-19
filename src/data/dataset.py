"""
Dataset Loading and Processing for Multilingual OCR
Evidence-based dataset handling with optimizations for training efficiency
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
from PIL import Image, ImageEnhance
import json
import random
from typing import List, Tuple, Dict, Optional
import logging
from pathlib import Path
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Local imports
from ..preprocessing.indic_preprocessing import IndicPreprocessor
from ..config import DatasetConfig, ModelConfig

logger = logging.getLogger(__name__)

class MultilingualOCRDataset(Dataset):
    """
    Multilingual OCR Dataset supporting English, Hindi, and Punjabi
    
    Supports:
    - MJSynth (English synthetic data)
    - Mozhi (Indic script data)  
    - IndicSTR12 (Indic script benchmark)
    - Custom augmentations
    - Language-specific preprocessing
    
    Evidence: Mixed dataset training improves cross-lingual generalization
    """
    
    def __init__(self, 
                 dataset_paths: Dict[str, str],
                 split: str = 'train',
                 max_samples: Optional[int] = None,
                 augment: bool = True,
                 languages: List[str] = ['english', 'hindi', 'punjabi']):
        """
        Initialize multilingual dataset
        
        Args:
            dataset_paths: Dictionary mapping dataset names to paths
            split: Dataset split ('train', 'val', 'test')
            max_samples: Maximum samples to load (for debugging)
            augment: Whether to apply data augmentation
            languages: List of languages to include
        """
        
        self.dataset_paths = dataset_paths
        self.split = split
        self.max_samples = max_samples
        self.augment = augment
        self.languages = set(languages)
        
        # Initialize configuration
        self.model_config = ModelConfig()
        self.dataset_config = DatasetConfig()
        
        # Initialize preprocessing
        self.indic_preprocessor = IndicPreprocessor()
        
        # Character mappings
        self.char_to_idx = self.model_config.char_to_idx
        self.idx_to_char = self.model_config.idx_to_char
        
        # Load samples from all datasets
        self.samples = self._load_all_datasets()
        
        # Setup augmentations
        self.augmentation = self._get_augmentation() if augment else None
        
        logger.info(f"Loaded {len(self.samples)} samples for {split} split")
        logger.info(f"Languages: {sorted(self.languages)}")
    
    def _load_all_datasets(self) -> List[Dict]:
        """
        Load samples from all specified datasets
        
        Returns:
            List of sample dictionaries
            
        Evidence: Multi-dataset training improves robustness and generalization
        """
        all_samples = []
        
        # Load MJSynth (English)
        if 'mjsynth' in self.dataset_paths and 'english' in self.languages:
            mjsynth_samples = self._load_mjsynth(self.dataset_paths['mjsynth'])
            all_samples.extend(mjsynth_samples)
            logger.info(f"Loaded {len(mjsynth_samples)} MJSynth samples")
        
        # Load Mozhi (Indic)
        if 'mozhi' in self.dataset_paths and ('hindi' in self.languages or 'punjabi' in self.languages):
            mozhi_samples = self._load_mozhi(self.dataset_paths['mozhi'])
            all_samples.extend(mozhi_samples)
            logger.info(f"Loaded {len(mozhi_samples)} Mozhi samples")
        
        # Load IndicSTR12 (Indic benchmark)
        if 'indicstr12' in self.dataset_paths and ('hindi' in self.languages or 'punjabi' in self.languages):
            indicstr_samples = self._load_indicstr12(self.dataset_paths['indicstr12'])
            all_samples.extend(indicstr_samples)
            logger.info(f"Loaded {len(indicstr_samples)} IndicSTR12 samples")
        
        # Shuffle and limit samples
        random.shuffle(all_samples)
        if self.max_samples:
            all_samples = all_samples[:self.max_samples]
        
        return all_samples
    
    def _load_mjsynth(self, dataset_path: str) -> List[Dict]:
        """
        Load MJSynth dataset for English text recognition
        
        Args:
            dataset_path: Path to MJSynth dataset
            
        Returns:
            List of sample dictionaries
            
        Evidence: MJSynth provides 9M English word images for robust training
        """
        samples = []
        
        # MJSynth has a specific directory structure
        # annotation_train.txt contains image_path label pairs
        annotation_file = os.path.join(dataset_path, f'annotation_{self.split}.txt')
        
        if not os.path.exists(annotation_file):
            logger.warning(f"MJSynth annotation file not found: {annotation_file}")
            return samples
        
        with open(annotation_file, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    parts = line.strip().split('\t')
                    if len(parts) >= 2:
                        img_path = os.path.join(dataset_path, parts[0])
                        text = parts[1]
                        
                        # Validate image exists and text is valid
                        if os.path.exists(img_path) and self._is_valid_text(text, 'english'):
                            samples.append({
                                'image_path': img_path,
                                'text': text,
                                'language': 'english',
                                'dataset': 'mjsynth'
                            })
                
                except Exception as e:
                    logger.warning(f"Error processing MJSynth line: {line.strip()}, Error: {e}")
                    continue
        
        return samples
    
    def _load_mozhi(self, dataset_path: str) -> List[Dict]:
        """
        Load Mozhi dataset for Indic script recognition
        
        Args:
            dataset_path: Path to Mozhi dataset
            
        Returns:
            List of sample dictionaries
            
        Evidence: Mozhi dataset provides authentic Indic script samples
        Format: {split}_gt.txt with tab-separated image_path and text
        """
        samples = []
        
        # Mozhi actual structure: data/datasets/mozhi/{split}/{split}_gt.txt
        split_path = os.path.join(dataset_path, self.split)
        if not os.path.exists(split_path):
            logger.warning(f"Mozhi split directory not found: {split_path}")
            return samples
        
        # Ground truth file format: {split}_gt.txt
        gt_file = os.path.join(split_path, f'{self.split}_gt.txt')
        if not os.path.exists(gt_file):
            logger.warning(f"Mozhi ground truth file not found: {gt_file}")
            return samples
        
        with open(gt_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    line = line.strip()
                    if not line:
                        continue
                    
                    # Split on tab: image_path \t text
                    parts = line.split('\t')
                    if len(parts) != 2:
                        logger.warning(f"Invalid line format in {gt_file}:{line_num}: {line}")
                        continue
                    
                    img_rel_path, text = parts
                    img_path = os.path.join(split_path, img_rel_path)
                    
                    # Validate image exists and text is Punjabi
                    if os.path.exists(img_path) and self._is_valid_text(text, 'punjabi'):
                        samples.append({
                            'image_path': img_path,
                            'text': text,
                            'language': 'punjabi',
                            'dataset': 'mozhi'
                        })
                    elif not os.path.exists(img_path):
                        logger.warning(f"Image not found: {img_path}")
                
                except Exception as e:
                    logger.warning(f"Error processing line {line_num} in {gt_file}: {line}, Error: {e}")
                    continue
        
        return samples
    
    def _load_indicstr12(self, dataset_path: str) -> List[Dict]:
        """
        Load IndicSTR12 benchmark dataset
        
        Args:
            dataset_path: Path to IndicSTR12 dataset
            
        Returns:
            List of sample dictionaries
            
        Evidence: IndicSTR12 provides standardized Indic OCR evaluation
        """
        samples = []
        
        # IndicSTR12 structure varies by language
        lang_mapping = {
            'hindi': 'Hindi',
            'punjabi': 'Punjabi'
        }
        
        for lang, folder_name in lang_mapping.items():
            if lang not in self.languages:
                continue
                
            lang_path = os.path.join(dataset_path, folder_name, self.split)
            if not os.path.exists(lang_path):
                continue
            
            # Look for ground truth file
            gt_file = os.path.join(lang_path, 'gt.txt')
            if not os.path.exists(gt_file):
                logger.warning(f"IndicSTR12 gt file not found: {gt_file}")
                continue
            
            with open(gt_file, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        parts = line.strip().split('\t')
                        if len(parts) >= 2:
                            img_name = parts[0]
                            text = parts[1]
                            img_path = os.path.join(lang_path, 'images', img_name)
                            
                            if os.path.exists(img_path) and self._is_valid_text(text, lang):
                                samples.append({
                                    'image_path': img_path,
                                    'text': text,
                                    'language': lang,
                                    'dataset': 'indicstr12'
                                })
                    
                    except Exception as e:
                        logger.warning(f"Error processing IndicSTR12 line: {line.strip()}, Error: {e}")
                        continue
        
        return samples
    
    def _is_valid_text(self, text: str, language: str) -> bool:
        """
        Validate text based on character set and language
        
        Args:
            text: Text string to validate
            language: Language identifier
            
        Returns:
            True if text is valid
            
        Evidence: Text validation prevents training instability from invalid labels
        """
        if not text or len(text) == 0:
            return False
        
        if len(text) > self.model_config.max_text_length:
            return False
        
        # Check if all characters are in vocabulary
        for char in text:
            if char not in self.char_to_idx:
                return False
        
        return True
    
    def _get_augmentation(self):
        """
        Get data augmentation pipeline
        
        Returns:
            Albumentations composition
            
        Evidence: Augmentation improves model robustness and generalization
        """
        return A.Compose([
            # Geometric transformations
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.1,
                rotate_limit=3,
                border_mode=cv2.BORDER_CONSTANT,
                value=255,
                p=0.5
            ),
            
            # Perspective transformation (simulates camera angles)
            A.Perspective(scale=(0.05, 0.1), p=0.3),
            
            # Noise and blur
            A.OneOf([
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.5),
                A.GaussianBlur(blur_limit=3, p=0.5),
                A.MotionBlur(blur_limit=3, p=0.3)
            ], p=0.4),
            
            # Brightness and contrast
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.5
            ),
            
            # Normalization
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            
            ToTensorV2()
        ])
    
    def _text_to_sequence(self, text: str) -> List[int]:
        """
        Convert text string to sequence of character indices
        
        Args:
            text: Text string
            
        Returns:
            List of character indices
        """
        return [self.char_to_idx.get(char, self.char_to_idx['<UNK>']) for char in text]
    
    def _load_and_preprocess_image(self, image_path: str, language: str) -> np.ndarray:
        """
        Load and preprocess image based on language
        
        Args:
            image_path: Path to image file
            language: Language identifier for specific preprocessing
            
        Returns:
            Preprocessed image array
        """
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Convert to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply language-specific preprocessing
        if language in ['hindi', 'punjabi']:
            # Apply Indic preprocessing
            image = self.indic_preprocessor.preprocess_image(image, language)
        
        # Resize to standard height while maintaining aspect ratio
        target_height = self.dataset_config.image_height
        height, width = image.shape[:2]
        
        if height != target_height:
            new_width = int(width * target_height / height)
            image = cv2.resize(image, (new_width, target_height))
        
        # Pad or crop to standard width
        current_width = image.shape[1]
        target_width = self.dataset_config.image_width
        
        if current_width < target_width:
            # Pad with white
            pad_width = target_width - current_width
            image = cv2.copyMakeBorder(
                image, 0, 0, 0, pad_width,
                cv2.BORDER_CONSTANT, value=[255, 255, 255]
            )
        elif current_width > target_width:
            # Crop from center
            start_x = (current_width - target_width) // 2
            image = image[:, start_x:start_x + target_width]
        
        return image
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get dataset item
        
        Args:
            idx: Sample index
            
        Returns:
            Dictionary with image, text sequence, and metadata
        """
        sample = self.samples[idx]
        
        try:
            # Load and preprocess image
            image = self._load_and_preprocess_image(sample['image_path'], sample['language'])
            
            # Apply augmentation if training
            if self.augmentation and self.split == 'train':
                augmented = self.augmentation(image=image)
                image = augmented['image']
            else:
                # Just normalize and convert to tensor
                normalize = A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                normalized = normalize(image=image)
                image = torch.from_numpy(normalized['image']).permute(2, 0, 1).float()
            
            # Convert text to sequence
            text_sequence = self._text_to_sequence(sample['text'])
            text_length = len(text_sequence)
            
            # Pad sequence to max length
            if text_length < self.model_config.max_text_length:
                text_sequence.extend([self.char_to_idx['<PAD>'] for _ in range(self.model_config.max_text_length - text_length)])
            else:
                text_sequence = text_sequence[:self.model_config.max_text_length]
                text_length = self.model_config.max_text_length
            
            return {
                'image': image,
                'text_sequence': torch.tensor(text_sequence, dtype=torch.long),
                'text_length': torch.tensor(text_length, dtype=torch.long),
                'text': sample['text'],
                'language': sample['language'],
                'dataset': sample['dataset']
            }
            
        except Exception as e:
            logger.error(f"Error processing sample {idx}: {e}")
            # Return a dummy sample to prevent training interruption
            dummy_image = torch.zeros((3, self.dataset_config.image_height, self.dataset_config.image_width))
            dummy_sequence = [self.char_to_idx['<PAD>'] for _ in range(self.model_config.max_text_length)]
            
            return {
                'image': dummy_image,
                'text_sequence': torch.tensor(dummy_sequence, dtype=torch.long),
                'text_length': torch.tensor(1, dtype=torch.long),
                'text': '',
                'language': 'english',
                'dataset': 'dummy'
            }

def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Custom collate function for DataLoader
    
    Args:
        batch: List of dataset samples
        
    Returns:
        Batched data dictionary
        
    Evidence: Custom collation handles variable-length sequences efficiently
    """
    images = torch.stack([item['image'] for item in batch])
    text_sequences = torch.stack([item['text_sequence'] for item in batch])
    text_lengths = torch.stack([item['text_length'] for item in batch])
    
    # Calculate image widths (for CTC)
    image_widths = torch.tensor([item['image'].shape[2] for item in batch], dtype=torch.long)
    
    return {
        'images': images,
        'text_sequences': text_sequences,
        'text_lengths': text_lengths,
        'image_widths': image_widths,
        'texts': [item['text'] for item in batch],
        'languages': [item['language'] for item in batch],
        'datasets': [item['dataset'] for item in batch]
    }

def create_dataloaders(dataset_paths: Dict[str, str],
                      batch_size: int = 32,
                      num_workers: int = 4,
                      languages: List[str] = ['english', 'hindi', 'punjabi']) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders
    
    Args:
        dataset_paths: Dictionary mapping dataset names to paths
        batch_size: Batch size for training
        num_workers: Number of worker processes
        languages: List of languages to include
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
        
    Evidence: Separate data loaders enable proper train/val/test evaluation
    """
    
    # Create datasets
    train_dataset = MultilingualOCRDataset(
        dataset_paths=dataset_paths,
        split='train',
        augment=True,
        languages=languages
    )
    
    val_dataset = MultilingualOCRDataset(
        dataset_paths=dataset_paths,
        split='val',
        augment=False,
        languages=languages
    )
    
    test_dataset = MultilingualOCRDataset(
        dataset_paths=dataset_paths,
        split='test',
        augment=False,
        languages=languages
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    logger.info(f"Created dataloaders: Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}")
    
    return train_loader, val_loader, test_loader
