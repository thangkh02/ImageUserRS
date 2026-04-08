# PixelRec Real Pipeline Setup - Executive Summary

**Status:** Ready for deployment  
**Target:** Move from notebook demo to production pipeline  
**Estimated Time:** Phase 1 (10 min) + Phase 2 (2-4 hrs) + Phase 3 (3-5 hrs)

---

## 🎯 What You're Getting

| Component | Location | Purpose |
|-----------|----------|---------|
| **Deployment Guide** | `PRODUCTION_DEPLOYMENT_GUIDE.md` | Complete step-by-step instructions |
| **Sample Generator** | `dataset/create_sample.py` | Auto-generate 10K interactions for testing |
| **Config Template** | `code/IDNet/sample_mini.yaml` | Pre-configured baseline settings |
| **Quick Start** | `quickstart_deployment.py` | Automated Phase 1 execution |
| **This File** | `DEPLOYMENT_PLAN.md` | You are here |

---

## 🚀 Quick Start (5 minutes)

```bash
# 1. Generate sample data
cd D:\Project\PixelRec
python dataset/create_sample.py

# 2. Run automated setup & training
python quickstart_deployment.py

# Expected output after ~10 mins:
# "🎉 DEPLOYMENT SUCCESSFUL!"
# "Best valid result: Recall@10=X.XXX"
```

---

## 📊 Architecture Overview

```
NOTEBOOK (OLD - STOP USING)              PIPELINE (NEW - USE THIS)
├── Synthetic data                       ├── Real CSV data (dataset/sample_mini.csv)
├── Ad-hoc training loop                 ├── Config-driven (YAML)
├── Single GPU only                      ├── Multi-GPU support (DDP)
└── No checkpointing                     └── Automatic checkpointing

ENTRYPOINTS
├── main.py ← You run this (launcher)
└── run.py  ← Auto-called with DDP

FLOW
  main.py (DDP setup)
    ↓
  run.py (trainer loop)
    ├── Config() → Load YAML
    ├── load_data() → Read CSV
    ├── build_dataloader() → Batch data
    ├── get_model() → Load model class
    ├── Trainer() → Training loop
    └── return {best_valid, test_result}
```

---

## 📁 File Organization

```
Project/
├── code/
│   ├── main.py ........................ ← LAUNCHER (you invoke this)
│   ├── run.py ......................... ← Core trainer
│   ├── generate_lmdb.py ............... ← For PixelNet image encoding
│   ├── IDNet/
│   │   ├── sample_mini.yaml ........... ← NEW: Test config
│   │   ├── sasrec.yaml ................ ← Real configs
│   │   └── *.py ....................... ← Model implementations
│   ├── PixelNet/ ...................... ← For Phase 3
│   └── REC/
│       ├── config/ .................... ← Config loader
│       ├── data/ ...................... ← Data loaders
│       ├── model/ ..................... ← Model architecture
│       ├── trainer/ ................... ← Training loop
│       └── evaluator/ ................. ← Metrics (Recall@K, NDCG@K)
│
├── dataset/
│   ├── create_sample.py ............... ← NEW: Generate test data
│   ├── sample_mini.csv ................ ← NEW: Auto-generated (10K interactions)
│   ├── PixelRec50K.csv ................ ← REAL: Full dataset (if downloaded)
│   ├── covers/ ........................ ← Item images (for PixelNet)
│   └── covers.lmdb .................... ← Image index (if generated)
│
├── log/
│   └── {timestamp}/ ................... ← Training outputs (auto-created)
│       ├── INFO.log ................... ← Training logs
│       ├── best_model.pth ............. ← Best checkpoint
│       └── tensorboard/ ............... ← Metrics visualization
│
├── PRODUCTION_DEPLOYMENT_GUIDE.md ..... ← MAIN REFERENCE (read this!)
├── DEPLOYMENT_PLAN.md ................. ← This file
└── quickstart_deployment.py ........... ← Automated setup
```

---

## 📋 Expected Data Format

**CSV Format (no header):**
```
i00001,u00001,1609459200
i00005,u00002,1609459210
i00003,u00003,1609459220
```

**Mapping:**
- Column 1 (item_id): String like "i00001" (not integer!)
- Column 2 (user_id): String like "u00001"  
- Column 3 (timestamp): Unix timestamp

**Location:** `dataset/{dataset_name}.csv`  
**Config:** 
```yaml
dataset: sample_mini  # Reads dataset/sample_mini.csv
data_path: ../dataset
```

---

## 🎬 Three Phases of Deployment

### Phase 1: Test Baseline (10 min)
**Goal:** Verify entire pipeline works end-to-end

```bash
cd D:\Project\PixelRec

# Generate test data
python dataset/create_sample.py

# Run training
python code/main.py --device 0 --config_file code/IDNet/sample_mini.yaml
```

**Verify success:**
- Logs show "Epoch 1:", "valid result:", "Best valid result:", "test result:"
- No CUDA errors
- Checkpoint saved

### Phase 2: Real Dataset (2-4 hours)
**Goal:** Train on full PixelRec50K if available

**Prerequisite:** Download from https://drive.google.com/drive/folders/1vR1lgQUZCy1cuhzPkM2q7AsdYRP43feQ  
**Place:** `dataset/PixelRec50K.csv`

```bash
# Create production config (or use existing code/IDNet/sasrec.yaml)
# Then run:
python code/main.py --device 0,1,2,3 --config_file code/IDNet/sasrec.yaml
```

### Phase 3: PixelNet with Images (3-5 hours)
**Goal:** Add visual encoder for end-to-end learning

**Prerequisites:**
- Item images in `dataset/covers/i00001.jpg`, etc.
- Generate LMDB: `python code/generate_lmdb.py ...`

```bash
python code/main.py --device 0 --config_file code/PixelNet/sample_mini_pixel.yaml
```

---

## 🔧 Quick Commands Reference

### Verify Setup
```bash
# Check sample data created
head -5 dataset/sample_mini.csv

# Load config
python code -c "from REC.config import Config; Config(['IDNet/sample_mini.yaml'])"

# Load data
python code -c "from REC.data import load_data; load_data(Config(['IDNet/sample_mini.yaml']))"
```

### Train Models
```bash
# Single GPU baseline
python code/main.py --device 0 --config_file code/IDNet/sample_mini.yaml

# Multi-GPU (2 GPUs)
python code/main.py --device 0,1 --config_file code/IDNet/sasrec.yaml

# PixelNet (requires images)
python code/main.py --device 0 --config_file code/PixelNet/sample_mini_pixel.yaml
```

### Monitor Training
```bash
# Watch logs in real-time
# After training starts, log location: log/{timestamp}/INFO.log
tail -f log/*/INFO.log

# Check best results
grep "Best valid result" log/*/INFO.log
grep "test result" log/*/INFO.log
```

---

## 📊 Expected Results

### Baseline (IDNet-SASRec on sample_mini)
```
Best valid result: 
  Recall@5: 0.05 - 0.15 (sample data, small model)
  Recall@10: 0.08 - 0.25
  NDCG@10: 0.03 - 0.12

Test result:
  (Slightly lower than validation)
```

### Production (IDNet-SASRec on PixelRec50K)
```
Expected:
  Recall@5: 0.15 - 0.25
  Recall@10: 0.22 - 0.35
  NDCG@10: 0.10 - 0.18

This varies based on:
  - Embedding size (64 vs 256)
  - Number of layers (2 vs 4)
  - Training iterations (50 vs 500 epochs)
```

### PixelNet (End-to-end with images)
```
Expected improvement over baseline:
  +10-30% on top-k metrics
  Reason: Visual information adds signal

Example:
  IDNet Recall@10: 0.30
  PixelNet Recall@10: 0.35-0.39 (+15-30%)
```

---

## ⚠️ Common Issues & Fixes

| Issue | Fix |
|-------|-----|
| "dataset/sample_mini.csv not found" | Run `python dataset/create_sample.py` |
| "Model SASRec not found" | Check `code/REC/model/IDNet/sasrec.py` exists |
| "Config key not found" | Ensure YAML file valid, no typos |
| "CUDA out of memory" | Reduce batch_size in config (256 → 128) |
| "DDP initialization error" | Try single GPU first: `--device 0` |
| "Image encoder not found" | Install: `pip install timm` |

---

## 📖 Where to Read For More Details

1. **PRODUCTION_DEPLOYMENT_GUIDE.md** ← READ THIS FIRST
   - Complete step-by-step with all commands
   - Data format specifications
   - Config parameter reference
   - Troubleshooting guide

2. **quickstart_deployment.py** ← RUN THIS FOR AUTOMATION
   - Automated Phase 1 setup
   - Verification at each step
   - Error handling

3. **Code documentation** (in notebooks folder - for reference only):
   - NOTEBOOK_FIXES_SUMMARY.md
   - EXTENSION_CODE_VINET_PIXELNET.md
   - QUICK_START.md

---

## ✅ Deployment Checklist

- [ ] Read: PRODUCTION_DEPLOYMENT_GUIDE.md (30 min)
- [ ] Run: `python dataset/create_sample.py` (2 min)
- [ ] Run: `python quickstart_deployment.py` (15 min)
- [ ] Verify: Logs show "Best valid result" ✓
- [ ] Success: Checkpoint saved to log/{timestamp}/
- [ ] Next: Follow Phase 2 for real data (if available)
- [ ] Then: Phase 3 for PixelNet (if images available)

---

## 🎓 Learning Resources

**Paper:** https://arxiv.org/pdf/2309.06789.pdf  
**Official Repo:** https://github.com/westlake-repl/PixelRec  
**Dataset:** https://drive.google.com/drive/folders/1vR1lgQUZCy1cuhzPkM2q7AsdYRP43feQ

---

## 📝 Key Differences: Notebook vs Pipeline

| Aspect | Notebook (Old) | Pipeline (New) |
|--------|---|---|
| **Data** | Synthetic | Real CSV (configurable) |
| **Training** | Inline loops | Trainer class (structured) |
| **Config** | Hardcoded | YAML files |
| **Multi-GPU** | Unsupported | DDP (distributed) |
| **Checkpointing** | Manual save | Automatic |
| **Evaluation** | Ad-hoc | Structured metrics |
| **Reproducibility** | Limited | Full with seeds |
| **Production-ready** | No | Yes |

---

## 🚀 Your Next Step

**→ Open:** `PRODUCTION_DEPLOYMENT_GUIDE.md`  
**→ Follow:** Phase 1 (take 10 minutes)  
**→ Run:** All commands step-by-step  
**→ Verify:** Training completes successfully  

**Good luck! 🎉**
