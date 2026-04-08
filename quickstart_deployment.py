#!/usr/bin/env python
"""
PixelRec Production Deployment - Quick Start Script

This script automates Phase 1 of the deployment:
1. Create sample dataset
2. Verify config
3. Verify data loading
4. Run baseline training
"""

import os
import sys
import subprocess
import time

def run_command(cmd, description):
    """Run a command and report status."""
    print(f"\n{'='*60}")
    print(f"📌 {description}")
    print(f"{'='*60}")
    print(f"$ {cmd}\n")
    
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"\n❌ FAILED: {description}")
        return False
    
    print(f"\n✅ SUCCESS: {description}")
    return True

def main():
    """Main deployment flow."""
    print("\n" + "="*60)
    print("🚀 PixelRec Production Deployment - Quick Start")
    print("="*60)
    
    # Phase 1: Create sample data
    print("\n\n>>> PHASE 1: Create Sample Dataset")
    if not run_command(
        "cd /d D:\\Project\\PixelRec && python dataset/create_sample.py",
        "Generate sample_mini.csv (10K interactions)"
    ):
        return False
    
    time.sleep(2)
    
    # Phase 2: Verify config
    print("\n\n>>> PHASE 2: Verify Config Loading")
    config_test = """cd /d D:\\Project\\PixelRec\\code && python -c "
from REC.config import Config
config = Config(['IDNet/sample_mini.yaml'])
print(f'✓ Config loaded successfully')
print(f'  Model: {config[\"model\"]}')
print(f'  Dataset: {config[\"dataset\"]}')
print(f'  Data path: {config[\"data_path\"]}')
print(f'  Batch size: {config[\"batch_size\"]}')
print(f'  Epochs: {config[\"epochs\"]}')
" """
    
    if not run_command(config_test, "Load and verify config"):
        return False
    
    time.sleep(2)
    
    # Phase 3: Verify data loading
    print("\n\n>>> PHASE 3: Verify Data Loading")
    data_test = """cd /d D:\\Project\\PixelRec\\code && python -c "
from REC.config import Config
from REC.data import load_data
config = Config(['IDNet/sample_mini.yaml'])
data = load_data(config)
print(f'✓ Data loaded successfully')
print(f'  Users: {data.user_num}')
print(f'  Items: {data.item_num}')
print(f'  Interactions: {len(data.inter_feat)}')
print(f'  User sequences: {len(data.user_seq)}')
print(f'  Avg items per user: {len(data.inter_feat) / data.user_num:.2f}')
" """
    
    if not run_command(data_test, "Load and verify data"):
        return False
    
    time.sleep(2)
    
    # Phase 4: Verify model loading
    print("\n\n>>> PHASE 4: Verify Model Loading")
    model_test = """cd /d D:\\Project\\PixelRec\\code && python -c "
from REC.config import Config
from REC.data import load_data
from REC.utils import get_model
config = Config(['IDNet/sample_mini.yaml'])
data = load_data(config)
model_class = get_model(config['model'])
print(f'✓ Model class loaded: {config[\"model\"]}')
print(f'  Class: {model_class}')
model = model_class(config, data)
print(f'  Model instantiated successfully')
print(f'  Parameters: {sum(p.numel() for p in model.parameters()):,}')
" """
    
    if not run_command(model_test, "Load and verify model"):
        return False
    
    time.sleep(2)
    
    # Phase 5: Run actual training
    print("\n\n>>> PHASE 5: Run IDNet-SASRec Baseline Training")
    print("\n⏱️  This will take 5-10 minutes on GPU...")
    print("📊 Watch the logs for:")
    print("   - 'Epoch X: train_loss=...'")
    print("   - 'valid result: Recall@...'")
    print("   - 'Best valid result'")
    print("   - 'test result'")
    print("\n" + "="*60 + "\n")
    
    train_cmd = "cd /d D:\\Project\\PixelRec\\code && python ../main.py --device 0 --config_file IDNet/sample_mini.yaml"
    result = subprocess.run(train_cmd, shell=True)
    
    if result.returncode != 0:
        print("\n❌ Training failed!")
        return False
    
    print("\n✅ Training completed!")
    
    # Summary
    print("\n\n" + "="*60)
    print("🎉 DEPLOYMENT SUCCESSFUL!")
    print("="*60)
    print("""
✅ Phase 1 Complete! You have:
   1. Created sample dataset (sample_mini.csv)
   2. Verified config system
   3. Verified data loading
   4. Verified model architecture
   5. Trained IDNet-SASRec baseline

📊 Next steps:
   1. Check logs: tail -50 log/<timestamp>/INFO.log
   2. Review results in log files
   3. When ready: Run on full dataset
      - python main.py --device 0 --config_file IDNet/pixelrec50k.yaml
   4. Then extend to PixelNet:
      - python main.py --device 0 --config_file PixelNet/sample_mini_pixel.yaml

📖 Full guide: PRODUCTION_DEPLOYMENT_GUIDE.md
""")
    
    return True

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
