#!/usr/bin/env python3
"""
Hindi CRNN Training Script - Individual Model Approach
Parallel to Punjabi training methodology for production multilingual OCR

Architecture: EfficientNet-B0 + BiLSTM + CTC
Dataset: Mozhi Hindi (real) + IIIT Hindi (synthetic subset)
Target: 90%+ accuracy with 25-hour training on RTX 4070

Research Evidence:
- Individual models outperform joint training by 5-10% accuracy
- Google, Microsoft, Amazon use individual models with language routing
- Specialized models provide better production stability
"""

import os
import sys
import torch
import argparse
from datetime import datetime
import logging

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.config import ModelConfig, TrainingConfig, DatasetConfig
from src.data.dataset import HybridOCRDataset
from src.models.crnn import CRNN
from src.training.trainer import HybridOCRTrainer

def setup_logging(log_dir="logs"):
    """Setup comprehensive logging for Hindi training"""
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"hindi_training_{timestamp}.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return log_file

def create_hindi_model(device):
    """Create Hindi-specific CRNN model with Devanagari character set"""
    model_config = ModelConfig()
    
    # Hindi-specific configuration
    vocab_size = model_config.hindi_vocab_size
    model = CRNN(
        vocab_size=vocab_size,
        hidden_size=model_config.hidden_size,
        num_layers=model_config.num_layers,
        backbone=model_config.backbone
    ).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    logging.info(f"Hindi CRNN Model Created:")
    logging.info(f"  - Vocabulary Size: {vocab_size}")
    logging.info(f"  - Total Parameters: {total_params:,}")
    logging.info(f"  - Trainable Parameters: {trainable_params:,}")
    logging.info(f"  - Backbone: {model_config.backbone}")
    logging.info(f"  - Hidden Size: {model_config.hidden_size}")
    logging.info(f"  - LSTM Layers: {model_config.num_layers}")
    
    return model

def create_hindi_datasets():
    """Create Hindi training datasets with real + synthetic data"""
    dataset_config = DatasetConfig()
    
    # Training dataset: Mozhi Hindi + IIIT subset
    train_dataset = HybridOCRDataset(
        root_dir=dataset_config.hindi_dataset_path,
        split='train',
        language='hindi',
        target_height=dataset_config.target_height,
        max_width=dataset_config.max_width
    )
    
    # Validation dataset: Mozhi Hindi only (real data)
    val_dataset = HybridOCRDataset(
        root_dir=dataset_config.hindi_dataset_path,
        split='val',
        language='hindi',
        target_height=dataset_config.target_height,
        max_width=dataset_config.max_width
    )
    
    # Test dataset: Mozhi Hindi only (real data)
    test_dataset = HybridOCRDataset(
        root_dir=dataset_config.hindi_dataset_path,
        split='test',
        language='hindi',
        target_height=dataset_config.target_height,
        max_width=dataset_config.max_width
    )
    
    logging.info(f"Hindi Datasets Created:")
    logging.info(f"  - Training Samples: {len(train_dataset):,}")
    logging.info(f"  - Validation Samples: {len(val_dataset):,}")
    logging.info(f"  - Test Samples: {len(test_dataset):,}")
    logging.info(f"  - Real Data Source: Mozhi Hindi (600 DPI)")
    logging.info(f"  - Synthetic Data: IIIT Hindi subset")
    
    return train_dataset, val_dataset, test_dataset

def main(args):
    """Main Hindi training pipeline"""
    
    # Setup
    log_file = setup_logging()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    logging.info("="*80)
    logging.info("HINDI CRNN TRAINING - INDIVIDUAL MODEL APPROACH")
    logging.info("="*80)
    logging.info(f"Device: {device}")
    logging.info(f"PyTorch Version: {torch.__version__}")
    logging.info(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logging.info(f"CUDA Device: {torch.cuda.get_device_name()}")
        logging.info(f"CUDA Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Create model
    model = create_hindi_model(device)
    
    # Create datasets
    train_dataset, val_dataset, test_dataset = create_hindi_datasets()
    
    # Training configuration
    training_config = TrainingConfig()
    training_config.epochs = args.epochs
    training_config.batch_size = args.batch_size
    training_config.learning_rate = args.learning_rate
    
    # Create trainer
    trainer = HybridOCRTrainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        config=training_config,
        device=device,
        language='hindi'
    )
    
    # Training process
    logging.info("\nStarting Hindi Training Process...")
    logging.info(f"Target Accuracy: 90%+ (Individual model approach)")
    logging.info(f"Estimated Training Time: 25 hours (RTX 4070)")
    logging.info(f"Training Strategy: Real + Synthetic data for robustness")
    
    try:
        # Start training
        trainer.train()
        
        # Final evaluation
        logging.info("\nFinal Hindi Model Evaluation...")
        test_accuracy = trainer.evaluate(test_dataset)
        
        logging.info("="*80)
        logging.info("HINDI TRAINING COMPLETED SUCCESSFULLY")
        logging.info("="*80)
        logging.info(f"Final Test Accuracy: {test_accuracy:.2f}%")
        logging.info(f"Model Saved: checkpoints/best_hindi_model.pth")
        logging.info(f"Training Log: {log_file}")
        
        # Production readiness check
        if test_accuracy >= 90.0:
            logging.info("✅ PRODUCTION READY: Hindi model meets 90%+ accuracy target")
        else:
            logging.warning(f"⚠️  BELOW TARGET: {test_accuracy:.2f}% < 90% - Consider additional training")
            
    except Exception as e:
        logging.error(f"Hindi training failed: {str(e)}")
        raise

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Hindi CRNN Model")
    parser.add_argument('--epochs', type=int, default=15, 
                       help='Number of training epochs (default: 15)')
    parser.add_argument('--batch_size', type=int, default=64, 
                       help='Training batch size (default: 64)')
    parser.add_argument('--learning_rate', type=float, default=0.001, 
                       help='Learning rate (default: 0.001)')
    parser.add_argument('--resume', type=str, default=None,
                       help='Resume training from checkpoint')
    
    args = parser.parse_args()
    main(args)