# PixelRec Production Deployment Guide
## From Demo Notebook → Real Pipeline

**Last Updated:** April 2026  
**Target:** Setup real training using repo entrypoints (not notebook)

---

## 📋 PART 1: UNDERSTAND THE REPO ARCHITECTURE

### 1.1 File Structure

```
code/
├── main.py              ← DDP Launcher (wraps run.py with multi-GPU)
├── run.py               ← Core trainer loop (loads config, model, trainer)
├── generate_lmdb.py     ← Generate LMDB for PixelNet images
├── IDNet/               ← ID-only model configs (YAML)
│   └── sasrec.yaml
├── ViNet/               ← Visual feature model configs
├── PixelNet/            ← End-to-end visual model configs  
├── overall/             ← Image encoder configs (ViT, Swin, BEiT, ResNet50)
└── REC/
    ├── config/          ← Config loader
    │   └── configurator.py
    ├── data/            ← Data loaders
    │   ├── dataload.py   (loads CSV)
    │   ├── dataset/      (train/val/test loaders)
    │   └── collate_fn.py
    ├── model/
    │   ├── IDNet/       ← Baseline models (SASRec, BERT4Rec, etc.)
    │   │   └── sasrec.py
    │   ├── ViNet/       ← Visual feature models (VBPR, ACF, etc.)
    │   └── PixelNet/    ← End-to-end models (MOSASRec, etc.)
    ├── trainer/
    │   ├── trainer.py    ← Training loop, validation, checkpointing
    │   └── hyper_tuning.py
    ├── evaluator/       ← Metrics (Recall@K, NDCG@K)
    └── utils/
        ├── utils.py      ← get_model(), get_logger()
        ├── argument_list.py ← Default parameters
        └── enum_type.py   ← InputType enum
```

### 1.2 Pipeline Flow

```
main.py (DDP setup)
  ↓
run.py
  ├── Config(config_files) → Load YAML
  ├── load_data(config) → Data(dataload.py) → Reads CSV
  ├── build_dataloader() → SEQTrainDataset, EvalDataset
  ├── get_model() → Imports model class (IDNet/ViNet/PixelNet)
  ├── Trainer(model, config)
  └── trainer.fit(train_loader, valid_loader)
      ├── train_epoch()
      ├── validate()
      ├── save_checkpoint()
      └── return best_result
```

### 1.3 Key Entry Points

| Component | File | Purpose |
|-----------|------|---------|
| **Launcher** | `main.py` + `run.py` | Multi-GPU training controller |
| **Config** | `REC/config/configurator.py` | Merges YAML + defaults |
| **Data** | `REC/data/dataload.py` | Loads CSV & remaps IDs |
| **Model** | `REC/model/{IDNet,ViNet,PixelNet}/*.py` | Model implementations |
| **Trainer** | `REC/trainer/trainer.py` | Training loop & checkpointing |
| **Evaluator** | `REC/evaluator/*.py` | Ranking metrics |

---

## 📊 PART 2: DATA FORMAT & PREPARATION

### 2.1 Expected Data Format

**Location:** `dataset/{dataset_name}.csv`

**Format:** CSV with columns `[item_id, user_id, timestamp]` (NO header or header row 0)

```csv
i00001,u00001,1609459200
i00005,u00001,1609459210
i00003,u00002,1609459220
...
```

**Important Notes:**
- `item_id` and `user_id` are **strings** (will be remapped to integers)
- `timestamp` is unix timestamp (integer)
- NO rating field (implicit feedback only - just view events)
- Config key: `dataset` = "file name without .csv"
- Default path: `data_path` = "dataset"

### 2.2 Default Configuration Parameters

From `REC/utils/argument_list.py`:

```python
# Dataset
'dataset': 'PixelRec50K'  # expects dataset/PixelRec50K.csv
'data_path': 'dataset'

# Data split (leave-one-out)
'split_ratio': [0.8, 0.1, 0.1]  # Not used for sequential models
'split': ['train', 'valid', 'test']
'leave_one_out': True  # Uses last item as test, -2 as valid

# Model
'model': 'SASRec'  # Model name (must match class in IDNet/ViNet/PixelNet)
'epochs': 500
'batch_size': 256

# Training
'learning_rate': 0.001
'optimizer': 'adam'
'dropout_prob': 0.5

# Evaluation
'eval_step': 1  # Every epoch
'top_k': [5, 10, 20]  # For Recall@K, NDCG@K
'valid_metric': 'Recall@10'  # For early stopping
'valid_metric_bigger': True   # Higher is better
'stopping_step': 10  # Early stopping patience

# Device
'device': 'cuda:0'  # Overridden by main.py
'gpu_id': 0
```

### 2.3 Create Sample Data for Fast Testing

**Goal:** Create a tiny dataset (~10K interactions) to test pipeline in 5-10 minutes

```bash
# 1. Create a Python script to generate sample data
cat > dataset/create_sample.py << 'EOF'
import pandas as pd
import numpy as np

n_users = 100
n_items = 200
n_interactions = 10000

np.random.seed(42)

interactions = []
for i in range(n_interactions):
    interactions.append({
        'item_id': f'i{np.random.randint(0, n_items):05d}',
        'user_id': f'u{np.random.randint(0, n_users):05d}',
        'timestamp': 1609459200 + i
    })

df = pd.DataFrame(interactions)
df = df.drop_duplicates(subset=['user_id', 'item_id'], keep='first')
df = df.sort_values('timestamp').reset_index(drop=True)

df.to_csv('dataset/sample_mini.csv', sep=',', header=False, index=False)
print(f"✓ Created sample_mini.csv with {len(df)} interactions")
print(f"  Users: {df['user_id'].nunique()}, Items: {df['item_id'].nunique()}")
EOF

# 2. Run it
cd /d D:\Project\PixelRec
python dataset/create_sample.py
```

### 2.4 Verify Data Format

```bash
# Check CSV format
head -5 dataset/sample_mini.csv

# Should output:
# i00001,u00001,1609459200
# i00005,u00002,1609459210
# ...
```

---

## 🚀 PART 3: RUNNING IDNet-SASRec BASELINE

### 3.1 Config File Setup

**Create:** `code/IDNet/sample_mini.yaml`

```yaml
# Model
model: SASRec
embedding_size: 64
n_heads: 2
n_layers: 2
hidden_dropout_prob: 0.1

# Training
epochs: 50
batch_size: 128
learning_rate: 0.001
optimizer: adam

# Data
dataset: sample_mini
data_path: ../dataset

# Evaluation
eval_step: 5
top_k: [5, 10, 20]
valid_metric: Recall@10
stopping_step: 10

# Device (overridden by main.py --device flag)
device: 'cuda:0'
gpu_id: 0

# Logging
log_level: INFO
save_model: True
```

### 3.2 Commands to Train IDNet-SASRec

**Option A: Single GPU (Recommended for Testing)**

```bash
cd /d D:\Project\PixelRec\code

# Test 1: Verify config loads
python -c "
from REC.config import Config
config = Config(['IDNet/sample_mini.yaml'])
print(f'✓ Config loaded: model={config[\"model\"]}, dataset={config[\"dataset\"]}')
print(f'✓ Data: {config[\"data_path\"]}/{config[\"dataset\"]}.csv')
"

# Test 2: Verify data loads
python -c "
from REC.config import Config
from REC.data import load_data
config = Config(['IDNet/sample_mini.yaml'])
data = load_data(config)
print(f'✓ Data loaded: users={data.user_num}, items={data.item_num}, interactions={len(data.inter_feat)}')
print(f'✓ Sequences built: {len(data.user_seq)} user sequences')
"

# Test 3: Run actual training (will use DDP with nproc_per_node=1)
python ../main.py --device 0 --config_file IDNet/sample_mini.yaml
```

**Option B: Multi-GPU (Production)**

```bash
cd /d D:\Project\PixelRec\code

# GPU 0,1 (uses nproc_per_node=2)
python ../main.py --device 0,1 --config_file IDNet/sample_mini.yaml

# GPU 0,1,2,3 (uses nproc_per_node=4)
python ../main.py --device 0,1,2,3 --config_file IDNet/sample_mini.yaml
```

### 3.3 Verification Checkpoints

After running training, verify:

```bash
# 1. Check logs
tail -20 D:\Project\PixelRec\log\<timestamp>\INFO.log

# Should contain:
# ✓ "Interaction feature loaded successfully from [dataset/sample_mini.csv]"
# ✓ "Training on device: cuda:0"
# ✓ "Epoch 1: train_loss=X.XXX valid_Recall@10=X.XXX"
# ✓ "Best valid result: Recall@10=X.XXX"

# 2. Check saved model
ls -la D:\Project\PixelRec\log\<timestamp>\*.pth

# Should see checkpoint files

# 3. Verify test results in log tail
# Should show: "test result: {'Recall@5': X.XXX, 'Recall@10': Y.YYY, 'NDCG@20': Z.ZZZ}"
```

---

## 🖼️ PART 4: EXTENDING TO PIXELNET WITH IMAGE ENCODER

### 4.1 Prerequisites for PixelNet

**Requirements:**
1. Real item images (JPEG format)
2. LMDB database of images
3. Image encoder model (ViT, Swin, BEiT, ResNet50)
4. PixelNet model implementation

### 4.2 Data Preparation for PixelNet

```bash
# 1. Prepare image folder
#    Expected: dataset/covers/{item_id}.jpg
#    Example: dataset/covers/i00001.jpg, i00002.jpg, etc.

# 2. Generate LMDB from image folder
cd /d D:\Project\PixelRec

python code/generate_lmdb.py \
  --dataset_path dataset \
  --image_folder dataset/covers \
  --lmdb_path dataset/covers.lmdb \
  --img_size 224

# Should output:
# ✓ Loaded X images from dataset/covers/
# ✓ Generated LMDB at dataset/covers.lmdb
```

### 4.3 PixelNet Configuration

**Create:** `code/PixelNet/sample_mini_pixel.yaml`

```yaml
# Model
model: MOSASRec  # PixelNet model for sequential recommendation
embedding_size: 64
n_heads: 2
n_layers: 2
hidden_dropout_prob: 0.1

# Image encoder
image_encoder_model: vit_base_patch16_224
image_encoder_path: pretrained  # Load pretrained weights
image_size: 224
freeze_image_encoder: False  # Train end-to-end
image_encoder_dropout: 0.1

# Training
epochs: 50
batch_size: 64  # Smaller due to image encoding overhead
learning_rate: 0.0001
optimizer: adam
warmup_steps: 100

# Data
dataset: sample_mini
data_path: ../dataset
image_path: ../dataset/covers.lmdb  # LMDB database

# Evaluation
eval_step: 5
top_k: [5, 10, 20]
valid_metric: Recall@10

# Device
device: 'cuda:0'
gpu_id: 0
```

### 4.4 Training PixelNet

```bash
cd /d D:\Project\PixelRec\code

# Test data loading with images
python -c "
from REC.config import Config
from REC.data import load_data
config = Config(['PixelNet/sample_mini_pixel.yaml'])
config['image_path'] = '../dataset/covers.lmdb'
data = load_data(config)
print(f'✓ Data with images loaded: users={data.user_num}, items={data.item_num}')
"

# Run PixelNet training
python ../main.py --device 0 --config_file PixelNet/sample_mini_pixel.yaml
```

---

## 📝 PART 5: STEP-BY-STEP DEPLOYMENT PLAN

### Phase 1: Verify Pipeline Works (Day 1)

**Goal:** Confirm data loading, model instantiation, training loop all work

Steps:
```
1. [ ] Create sample_mini.csv (10K interactions)
2. [ ] Copy entire dataset/ and code/ folders locally for testing
3. [ ] Create IDNet/sample_mini.yaml config
4. [ ] Run: python -c "from REC.config import Config; Config(['IDNet/sample_mini.yaml'])"
5. [ ] Verify Config loads without error
6. [ ] Run: python code/main.py --device 0 --config_file code/IDNet/sample_mini.yaml
7. [ ] Wait 5-10 mins for training to complete
8. [ ] Check logs for: "Best valid result: Recall@10=..."
9. [ ] SUCCESS if metrics printed ✓
```

**Command to run everything:**
```bash
cd D:\Project\PixelRec
python dataset/create_sample.py
python code/main.py --device 0 --config_file code/IDNet/IDNet/sample_mini.yaml
```

### Phase 2: Run on Full Dataset (Day 2)

**Goal:** Train on complete PixelRec50K if available

**Prerequisite:** Obtain real dataset files:
- Download from: https://drive.google.com/drive/folders/1vR1lgQUZCy1cuhzPkM2q7AsdYRP43feQ
- Extract to: `dataset/PixelRec50K.csv`

```bash
# Create production config
cat > code/IDNet/pixelrec50k.yaml << 'EOF'
model: SASRec
embedding_size: 256
n_heads: 4
n_layers: 4
inner_size: 512
epochs: 50
batch_size: 256
learning_rate: 0.001
dataset: PixelRec50K
data_path: ../dataset
eval_step: 1
top_k: [5, 10, 20]
valid_metric: Recall@10
stopping_step: 10
EOF

# Train (will take hours depending on GPU)
python code/main.py --device 0,1,2,3 --config_file code/IDNet/pixelrec50k.yaml
```

### Phase 3: Add Image Support (Phase 1 + PixelNet)

**Goal:** Train end-to-end with image encoder

```bash
# Prerequisites - check in phase 1
# 1. Verify dataset/covers/ has item images
# 2. Check if dataset/covers.lmdb exists (if not, generate it)

# Generate LMDB if needed
if [ ! -f dataset/covers.lmdb ]; then
  python code/generate_lmdb.py \
    --image_folder dataset/covers \
    --lmdb_path dataset/covers.lmdb
fi

# Run PixelNet
python code/main.py --device 0 --config_file code/PixelNet/sample_mini_pixel.yaml
```

---

## 🔧 PART 6: MINIMAL CODE CHANGES NEEDED

### 6.1 No Changes Required For:
- ✅ IDNet baseline (already implemented)
- ✅ Data loading (already supports CSV)
- ✅ Config system (already loads YAML)
- ✅ Training loop (already complete)

### 6.2 Only If Customizing Models:

**If you want to modify SASRec:**

```python
# File: code/REC/model/IDNet/sasrec.py
# This is already fully implemented
# Just adjust hyperparameters in YAML config
# NO code changes needed
```

**If you need custom metrics or losses:**

```python
# File: code/REC/evaluator/metrics.py
# Already has: Recall@K, NDCG@K, Hit@K, MAP@K
# Add custom metric if needed by extending this file
```

**If extending PixelNet:**

```python
# File: code/REC/model/PixelNet/mosasrec.py
# Already implemented with image encoder support
# Just modify config in YAML
```

---

## 📊 PART 7: MONITORING & RESULTS

### 7.1 Training Logs Location

```
log/
└── {TIMESTAMP}/
    ├── INFO.log           ← All training logs
    ├── tensorboard/       ← Tensorboard metrics
    ├── best_model.pth     ← Best checkpoint
    └── final_model.pth    ← Final checkpoint
```

### 7.2 Expected Output

```
===== IDNet-SASRec on PixelRec50K =====
Epoch 1: training loss: 0.8234
Epoch 1: valid result: Recall@5: 0.0234, Recall@10: 0.0456, NDCG@10: 0.0312
...
Epoch 50: valid result: Recall@5: 0.2145, Recall@10: 0.3456, NDCG@10: 0.2234

Best valid result: Recall@10: 0.3456 at epoch 45
Test result: Recall@5: 0.2134, Recall@10: 0.3421, NDCG@10: 0.2198
```

### 7.3 Compare IDNet vs ViNet vs PixelNet

```python
# After training each model, compare results

results = {
    'IDNet-SASRec': {'Recall@10': 0.3456, 'NDCG@10': 0.2234},
    'ViNet-VBPR': {'Recall@10': 0.4123, 'NDCG@10': 0.2845},
    'PixelNet-MOSASRec': {'Recall@10': 0.5234, 'NDCG@10': 0.3456},
}

for model, metrics in results.items():
    print(f"{model}: Recall@10={metrics['Recall@10']:.4f}, NDCG@10={metrics['NDCG@10']:.4f}")
```

---

## ✅ VERIFICATION CHECKLIST

Before claiming success:

- [ ] **Phase 1: IDNet Baseline**
  - [ ] sample_mini.csv created with ~10K interactions
  - [ ] IDNet/sample_mini.yaml config created
  - [ ] Training runs and completes: `python main.py --device 0 --config_file IDNet/sample_mini.yaml`
  - [ ] Logs show: "Best valid result: Recall@10=..."
  - [ ] No errors in training/validation loop
  - [ ] Checkpoint saved to log/{timestamp}/best_model.pth

- [ ] **Phase 2: Full Dataset (if available)**
  - [ ] PixelRec50K.csv loaded successfully
  - [ ] Data statistics printed (users, items, interactions)
  - [ ] Training converges (loss decreases)
  - [ ] Validation metrics improve over epochs
  - [ ] Test metrics printed at end

- [ ] **Phase 3: PixelNet (if images available)**
  - [ ] Images located in dataset/covers/
  - [ ] LMDB generated: dataset/covers.lmdb
  - [ ] MOSASRec model loads with image encoder
  - [ ] Training runs without CUDA memory errors
  - [ ] Image encoder parameters updated during training

---

## 🚨 TROUBLESHOOTING

| Problem | Solution |
|---------|----------|
| "FileNotFoundError: dataset/sample_mini.csv" | Run `python dataset/create_sample.py` first |
| "Config key 'model' not found" | Check YAML syntax, ensure `model: SASRec` line exists |
| "Model class SASRec not found" | Check file `code/REC/model/IDNet/sasrec.py` exists |
| "CUDA out of memory" | Reduce batch_size in config (e.g., 128 → 64) |
| "Distributed training fails" | Try single GPU: `python main.py --device 0` |
| "Image encoder not found" | Run `pip install timm` (for pre-trained models) |

---

## 📞 NEXT STEPS

1. **Do Phase 1 first** (test with sample data) - should take 10 mins
2. **If Phase 1 works**, proceed to Phase 2 (real data)
3. **Once Phase 2 completes**, move to Phase 3 (PixelNet)
4. **After all phases**, you have production pipeline ready

**Estimated Timeline:**
- Phase 1: 10 minutes
- Phase 2: 2-4 hours (depending on GPU)
- Phase 3: 3-5 hours (with image encoding overhead)

---

## 📎 REFERENCE CONFIGS

**All configs located in:**
- `code/IDNet/*.yaml` - ID-only models
- `code/ViNet/*.yaml` - Visual models
- `code/PixelNet/*.yaml` - End-to-end models
- `code/overall/*.yaml` - Image encoders (ViT, Swin, BEiT, ResNet50)

**To use different models, change config:** model: {SASRec, BERT4Rec, GRU4Rec, VBPR, ACF, etc.}
