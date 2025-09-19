#!/bin/bash
# Cleanup script for deployment-ready codebase
# Keep only essential files for production

echo "🧹 Cleaning up unnecessary files..."

# Remove test and debug files
rm -f test_*.py
rm -f validate_*.py
rm -f simulate_*.py
rm -f demo.py
rm -f complete_training.py

# Remove logs and temporary files
rm -rf logs/*
rm -f *.log
rm -f punjabi_training.log

# Remove checkpoints (we'll have final model in exports/)
rm -rf checkpoints/*

# Remove unused scripts
rm -f scripts/extract_mozhi_dataset.py
rm -f scripts/validate_mozhi_dataset.py
rm -f scripts/safe_training_monitor.py

# Remove development configs
rm -f .vscode/
rm -f __pycache__/
find . -name "*.pyc" -delete
find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null

# Remove benchmark and output folders (keep structure)
rm -rf benchmarks/results/*
rm -rf outputs/predictions/*
rm -rf outputs/visualizations/*

echo "✅ Cleanup complete!"
echo ""
echo "📁 ESSENTIAL FILES REMAINING:"
echo "├── train_fixed.py           # Working training script"
echo "├── exports/                 # Final trained models"
echo "├── src/"
echo "│   ├── models/crnn.py      # Model architecture"
echo "│   ├── config.py           # Configuration"
echo "│   ├── training/trainer.py # Training logic"
echo "│   ├── data/dataset.py     # Data loading"
echo "│   └── inference/          # Prediction code"
echo "├── data/datasets/mozhi/    # Training data"
echo "└── requirements.txt        # Dependencies"
echo ""
echo "🚀 READY FOR DEPLOYMENT!"