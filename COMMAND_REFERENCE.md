# PixelRec Production Pipeline - Command Reference

Quick copy-paste commands for immediate execution.

---

## Phase 1: Quick Test (10 minutes)

### Step 1: Generate Sample Data
```bash
cd D:\Project\PixelRec
python dataset/create_sample.py
```

**Expected output:**
```
✅ Sample dataset created: dataset/sample_mini.csv
   Unique users: 100
   Unique items: 200
   Total interactions: 10000
   Avg interactions per user: 5.67
```

### Step 2: Verify Data Exists
```bash
# Windows PowerShell
Get-Item .\dataset\sample_mini.csv
(Get-Content .\dataset\sample_mini.csv | Measure-Object -Line).Lines
head -c 100 .\dataset\sample_mini.csv
```

**Should see:**
```
i00001,u00001,1609459200
i00005,u00002,1609459210
...
```

### Step 3: Run Automated Verification & Training
```bash
cd D:\Project\PixelRec
python quickstart_deployment.py
```

**This will:**
1. ✓ Generate sample data
2. ✓ Verify config loads
3. ✓ Verify data loads
4. ✓ Verify model loads
5. ✓ Run 50 epochs of training

**Expected time:** 10 minutes on GPU  
**Success indicator:** "🎉 DEPLOYMENT SUCCESSFUL!"

---

## Phase 1 Alternative: Manual Steps

If quickstart fails, run manually:

### Verify Config
```bash
cd D:\Project\PixelRec\code
python -c "from REC.config import Config; Config(['IDNet/sample_mini.yaml']); print('✓ Config OK')"
```

### Verify Data
```bash
cd D:\Project\PixelRec\code
python -c "
from REC.config import Config
from REC.data import load_data

config = Config(['IDNet/sample_mini.yaml'])
data = load_data(config)
print(f'✓ Data loaded: {data.user_num} users, {data.item_num} items')
print(f'✓ Interactions: {len(data.inter_feat)}')
"
```

### Verify Model
```bash
cd D:\Project\PixelRec\code
python -c "
from REC.config import Config
from REC.utils import get_model
from REC.data import load_data

config = Config(['IDNet/sample_mini.yaml'])
data = load_data(config)
model_class = get_model(config['model'])
model = model_class(config, data)
print(f'✓ Model: {config[\"model\"]}')
print(f'✓ Parameters: {sum(p.numel() for p in model.parameters()):,}')
"
```

### Run Training (Single GPU)
```bash
cd D:\Project\PixelRec\code
python ../main.py --device 0 --config_file IDNet/sample_mini.yaml
```

**Progress will show:**
```
Epoch 1: training loss: 0.8234
Epoch 1: valid result: Recall@5: 0.0234, Recall@10: 0.0456, NDCG@10: 0.0312
...
Epoch 50: valid result: Recall@5: 0.2145, Recall@10: 0.3456, NDCG@10: 0.2234
Best valid result: Recall@10: 0.3456 at epoch 45
Test result: Recall@5: 0.2134, Recall@10: 0.3421, NDCG@10: 0.2198
```

---

## Phase 2: Full Dataset (if available)

### Check if Real Data Exists
```bash
# Windows
Get-ChildItem D:\Project\PixelRec\dataset\PixelRec50K.csv -ErrorAction SilentlyContinue

# If exists, should show file size (~2GB)
# If not, download from: https://drive.google.com/drive/folders/1vR1lgQUZCy1cuhzPkM2q7AsdYRP43feQ
```

### Create Config for Full Dataset
```bash
# Copy existing config or create new one:
# code/IDNet/pixelrec50k.yaml

# Then run:
cd D:\Project\PixelRec\code
python ../main.py --device 0 --config_file IDNet/pixelrec50k.yaml
```

### Multi-GPU Training (Recommended for Full Data)
```bash
# Use GPU 0,1,2,3
cd D:\Project\PixelRec\code
python ../main.py --device 0,1,2,3 --config_file IDNet/pixelrec50k.yaml

# Or just GPU 0,1
python ../main.py --device 0,1 --config_file IDNet/pixelrec50k.yaml
```

---

## Phase 3: PixelNet with Images

### Prerequisites: Image Folder Structure
```
dataset/covers/
├── i00001.jpg
├── i00002.jpg
├── i00003.jpg
...
```

### Generate LMDB Database from Images
```bash
cd D:\Project\PixelRec
python code/generate_lmdb.py \
  --image_folder dataset/covers \
  --lmdb_path dataset/covers.lmdb \
  --img_size 224
```

**Expected output:**
```
✓ Loaded 10000 images from dataset/covers/
✓ Generated LMDB at dataset/covers.lmdb
```

### Train PixelNet (Sample Data)
```bash
cd D:\Project\PixelRec\code
python ../main.py --device 0 --config_file PixelNet/sample_mini_pixel.yaml
```

### Train PixelNet (Full Data)
```bash
cd D:\Project\PixelRec\code
python ../main.py --device 0,1,2,3 --config_file PixelNet/pixelrec50k_pixel.yaml
```

---

## Monitoring & Analysis

### Watch Training in Real-Time
```bash
# Linux/Mac
tail -f D:\Project\PixelRec\log\*/INFO.log

# Windows PowerShell
Get-Content -Path "D:\Project\PixelRec\log\*\INFO.log" -Wait
```

### Check Best Results After Training
```bash
# Windows PowerShell
Get-Content D:\Project\PixelRec\log\*\INFO.log | Select-String "Best valid result"
Get-Content D:\Project\PixelRec\log\*\INFO.log | Select-String "test result"
```

### List All Training Checkpoints
```bash
# Windows PowerShell
Get-ChildItem D:\Project\PixelRec\log\ -Recurse -Filter "*.pth"
```

---

## Troubleshooting Commands

### Check if sample data was created
```bash
Test-Path D:\Project\PixelRec\dataset\sample_mini.csv
(Get-Content D:\Project\PixelRec\dataset\sample_mini.csv -TotalCount 10)
```

### Verify Python environment
```bash
python --version
python -m torch --version
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

### Check GPU availability
```bash
python -c "import torch; print(f'GPUs: {torch.cuda.device_count()}'); print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
```

### Clear old logs and caches
```bash
# Backup important logs first!
Remove-Item D:\Project\PixelRec\log\* -Recurse -Force
Remove-Item D:\Project\PixelRec\code\REC\__pycache__ -Recurse -Force
```

---

## Comparison: Individual Model Runs

### SASRec vs BERT4Rec vs GRU4Rec
```bash
cd D:\Project\PixelRec\code

# Run each baseline
python ../main.py --device 0 --config_file IDNet/sasrec.yaml
python ../main.py --device 0 --config_file IDNet/bert4rec.yaml
python ../main.py --device 0 --config_file IDNet/gru4rec.yaml

# Compare metrics from logs
Get-Content log\*/INFO.log | Select-String "test result"
```

### IDNet vs ViNet vs PixelNet
```bash
cd D:\Project\PixelRec\code

# IDNet baseline
python ../main.py --device 0 --config_file IDNet/sasrec.yaml

# ViNet (requires pre-extracted features)
python ../main.py --device 0 --config_file ViNet/vbpr.yaml

# PixelNet (requires images + LMDB)
python ../main.py --device 0 --config_file PixelNet/mosasrec.yaml

# Compare: tail -1 log/*/INFO.log (shows final test result)
```

---

## Performance Tuning

### Reduce Memory Usage (OOM Error)
```bash
# Edit config file (code/IDNet/sample_mini.yaml):
# Reduce batch_size
batch_size: 64  # was 128

# Reduce embedding_size
embedding_size: 32  # was 64

# Re-run
python ../main.py --device 0 --config_file IDNet/sample_mini.yaml
```

### Speedup Training
```bash
# Use more GPUs
python ../main.py --device 0,1,2,3 --config_file IDNet/pixelrec50k.yaml

# Reduce eval frequency
eval_step: 10  # was 5 (evaluates every 10 epochs)

# Increase batch size (if memory allows)
batch_size: 512  # was 256
```

### Better Results (Slower)
```bash
# Increase training
epochs: 500  # was 50
batch_size: 256

# Bigger model
embedding_size: 256  # was 64
n_layers: 4  # was 2
n_heads: 4  # was 2

# Better optimizer
learning_rate: 0.0001
warmup_steps: 100
```

---

## Integration with MLOps (Optional)

### Log to Weights & Biases
```bash
# First: pip install wandb

# Edit config:
log_wandb: True
wandb_project: "pixelrec-experiments"

# Run training
python ../main.py --device 0 --config_file IDNet/sample_mini.yaml

# Results auto-uploaded to wandb.ai
```

---

## One-Liners for Common Tasks

```bash
# Create data, verify setup, run training (all at once)
cd D:\Project\PixelRec && python dataset/create_sample.py && cd code && python ../main.py --device 0 --config_file IDNet/sample_mini.yaml

# Count how many completed trainings
Get-ChildItem D:\Project\PixelRec\log\ | Measure-Object -Line

# Find best result across all runs
Get-ChildItem D:\Project\PixelRec\log\*/INFO.log | ForEach-Object { Select-String "Best valid" $_ }

# Parse and extract metrics into CSV
Get-Content log\*/INFO.log | Select-String "test result" | ConvertFrom-Csv
```

---

## Summary of Files Created

```
✓ PRODUCTION_DEPLOYMENT_GUIDE.md ........ Full guide (read first!)
✓ DEPLOYMENT_PLAN.md ................... This overview
✓ COMMAND_REFERENCE.md ................. You are here (copy-paste commands)
✓ dataset/create_sample.py ............. Auto-generate test data
✓ code/IDNet/sample_mini.yaml .......... Test config
✓ quickstart_deployment.py ............. Automated Phase 1
```

**Start here:** `python quickstart_deployment.py`  
**Then read:** `PRODUCTION_DEPLOYMENT_GUIDE.md`  
**Reference:** This file for copy-paste commands
