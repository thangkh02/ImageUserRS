# PixelRec Notebook Refactoring - Change Log

## 📋 Tóm Tắt Các Thay Đổi Lớn

### ❌ Những vấn đề trong v1:
1. **Explicit Ratings (1-5 stars)** → Không bám sát paper (implicit feedback)
2. **Global 80/20 split** → Sai bản chất (paper dùng leave-one-out per user)
3. **MF model quá đơn giản** → Repo thực tế dùng sequential models
4. **MSE loss** → Paper dùng BPR loss (negative sampling)
5. **Không có image support** → PixelRec là multimodal, cần dự bị cho hình ảnh
6. **Không validation** → Repo có separate validation set

---

## ✅ Refactor v2 - Bám sát Paper & Repo:

### 1. **Data Format: Implicit Feedback**
**Before:**
```python
# v1: Explicit ratings
df.append({'user_id': u, 'item_id': i, 'rating': 1, 'timestamp': t})
```

**After:**
```python
# v2: Implicit feedback (just presence/click)
df.append({'user_id': u, 'item_id': i, 'timestamp': t})
```
📍 **File repo:** `code/REC/data/dataload.py` line 33-35 - dùng chính xác format này

---

### 2. **Data Split: Leave-One-Out Per User**
**Before:**
```python
# v1: Global 80/20
split_idx = int(0.8 * len(interactions_sorted))
train = interactions[:split_idx]
test = interactions[split_idx:]
```

**After:**
```python
# v2: Per user - train all except last 2, val = -2, test = -1
for user_id, group in df.groupby('user_id'):
    items = group['item_id'].values
    train:      items[:-2]    # All except last 2
    val:        items[-2]     # Second to last
    test:       items[-1]     # Last item
```
📍 **File repo:** `code/REC/data/dataload.py` line 85-96 - chính xác like này

---

### 3. **Sequential Model (không MF)**
**Before:**
```python
# v1: Simple Matrix Factorization
class MatrixFactorization(BaseRecommender):
    def forward(self, user_id, item_id):
        return (user_emb[user_id] * item_emb[item_id]).sum()
```

**After:**
```python
# v2: Sequential Transformer (SASRec-like)
class IDNetSequential(nn.Module):
    def forward(self, item_seq, neg_item_seq, mask):
        # Sequence encoding + target prediction
        # Input: [batch, seq_len+1] = item history + target
        # Output: BPR loss
```
📍 **File repo:** `code/REC/model/IdModel/sasrec.py` line 35-50 - architecture match

---

### 4. **Loss Function: BPR (Binary Ranking)**
**Before:**
```python
# v1: MSE loss
loss = (pred - rating) ** 2
```

**After:**
```python
# v2: BPR loss (neg sampling)
pos_score = (output * target_pos_emb).sum(dim=-1)
neg_score = (output * target_neg_emb).sum(dim=-1)
loss = -log(sigmoid(pos_score - neg_score))  # Masked by position
```
📍 **File repo:** `code/REC/model/IdModel/sasrec.py` line 58-60 - chính xác format

---

### 5. **Evaluation: Ranking Metrics (Recall@K, NDCG@K)**
**Before:**
```python
# v1: Rating-based metrics (RMSE)
rmse = np.sqrt(np.mean((pred - true_ratings) ** 2))
```

**After:**
```python
# v2: Ranking metrics
Recall@K   = |top_k ∩ true_items| / |true_items|
NDCG@K     = DCG@K / Ideal_DCG
```
📍 **File repo:** `code/REC/evaluator/metrics.py` - dùng ranking metrics

---

### 6. **Architecture Levels - Rõ Ràng Hơn**

| Level | Input | Feature Extraction | Model File | Status |
|-------|-------|-------------------|-----------|--------|
| **IDNet** | Item ID | None | `code/REC/model/IdModel/sasrec.py` | ✅ Implemented |
| **ViNet** | ID + Features | Pre-computed | `code/REC/model/ViNet/vbpr.py` | 🟡 TODO: demo |
| **PixelNet** | ID + Image | End-to-end | `code/REC/model/PixelNet/mosasrec.py` | 🟡 TODO: demo |

📍 Notebook giải thích rõ cấu trúc nhưng chỉ implement IDNet fully

---

### 7. **Data Structure - Consistency với Repo**

```
interactions_df:
├─ item_id      (1-indexed, 0 = padding)
├─ user_id      (1-indexed, 0 = padding)
└─ timestamp    (ordering reference)

user_sequences:
├─ user_1: [item1, item2, ..., itemN]  (sorted by timestamp)
├─ user_2: [...]
└─ ...

Split per user:
├─ train: user_seq[:-2]
├─ val:   [user_seq[-2]]
└─ test:  [user_seq[-1]]
```

---

## 🔍 File Mapping: Notebook ↔ Repo

### Data Loading
- `Notebook: load_interactions_from_csv()` → `Repo: REC/data/dataload.py:_load_inter_feat()`
- `Notebook: split_data_per_user()` → `Repo: REC/data/dataload.py:build()`

### Model
- `Notebook: IDNetSequential` → `Repo: REC/model/IdModel/sasrec.py:SASRec`
- `Notebook: SimpleTransformerEncoder` → `Repo: REC/model/layers.py:TransformerEncoder`

### Training
- `Notebook: train_epoch()` → `Repo: REC/trainer/trainer.py:_train_epoch()`
- `Notebook: prepare_batch_data()` → `Repo: REC/data/dataset/trainset.py:__getitem__()`

### Evaluation
- `Notebook: Evaluator.evaluate()` → `Repo: REC/evaluator/evaluator.py:evaluate()`
- `Notebook: Recall@K, NDCG@K` → `Repo: REC/evaluator/metrics.py`

---

## 🟡 Things NOT Fully Implemented (Why)

### 1. ViNet (Visual Pre-extracted Features)
**Why not?** Need pre-extracted features file which isn't in repo structure by default
**How to add?**
```python
# Load pre-extracted features
vis_features = np.load('pretrained_features.npy')  # [n_items, feat_dim]
# Concatenate with ID embedding
combined_emb = [id_emb, vis_features]
# Same training loop
```

### 2. PixelNet (End-to-End Image Encoding)
**Why not?** Requires:
- LMDB database (from `generate_lmdb.py` - needs real images)
- Image encoder (ViT, Swin, etc.) from `REC/model/load.py`
**How to add?**
```python
# In forward():
visual_encoder = load_model(config)  # From REC/model/load.py
item_emb = visual_encoder(raw_pixels)  # Encode images
seq_emb = item_emb + pos_emb  # Same as IDNet
```

### 3. Multi-GPU Training (DDP)
**Why not?** Notebook uses single GPU for simplicity
**How repo does it?** `code/run.py` uses `torch.distributed.run` + DDP

---

## 📁 File Organization - What's Config vs Logic

### ⚙️ Config Files (YAML) - NOT changed
```
code/IDNet/sasrec.yaml        # Model hyperparams (layers, dim, etc.)
code/overall/ViT.yaml          # Image encoder config
code/PixelNet/mosasrec.yaml   # PixelNet specific config
```
✅ These define architectures but actual logic in Python files

### 🐍 Logic Files (Python) - Refactored for alignment
```
code/REC/data/dataload.py     ← Data split logic
code/REC/model/IdModel/sasrec.py  ← Sequential model + BPR
code/REC/trainer/trainer.py   ← Training loop template
code/REC/evaluator/metrics.py ← Ranking metrics
```

---

## ✅ Checklist: What Works Now

- [x] Load implicit feedback from CSV
- [x] Leave-one-out per user data split
- [x] Build user sequences (sorted by time)
- [x] Sequential model (Transformer encoder)
- [x] BPR loss with negative sampling
- [x] Training loop
- [x] Validation/Test evaluation
- [x] Ranking metrics (Recall@K, NDCG@K)
- [ ] Pre-extracted visual features (ViNet)
- [ ] Image encoder integration (PixelNet)
- [ ] Multi-GPU DDP training
- [ ] Config-based model loading

---

## 🚀 How to Run

```bash
# Make sure you have the notebook
jupyter notebook PixelRec_Refactored.ipynb

# If you have actual data (PixelRec50K):
# - Download from Google Drive
# - Extract to dataset/PixelRec50K/
# - Update `load_interactions_from_csv()` path
```

---

## 📝 Key Design Decisions

1. **Why implicit feedback?**
   - Paper: "view events not explicit ratings"
   - More realistic recommender scenario
   
2. **Why leave-one-out per user?**
   - Standard in sequential recommendation
   - Prevents rating leakage
   
3. **Why BPR loss?**
   - Doesn't require rating scale
   - Works with implicit feedback
   
4. **Why ranking metrics?**
   - No ground truth ratings
   - Better for implicit feedback evaluation

5. **Why only IDNet implemented fully?**
   - Simplest to demo
   - ViNet/PixelNet need additional data/setup
   - Architecture should be clear for extension

---

## 🔧 TODO for Production Use

1. **Real Data**
   - [ ] Download PixelRec50K from Google Drive
   - [ ] Place in `dataset/PixelRec50K/`
   - [ ] Run `python generate_lmdb.py` for images

2. **ViNet Demo**
   - [ ] Load pre-extracted ViT features
   - [ ] Concatenate with ID embeddings
   - [ ] Compare performance vs IDNet

3. **PixelNet Demo**
   - [ ] Load visual encoder (ViT from torchvision)
   - [ ] Load images from LMDB
   - [ ] End-to-end training

4. **Hyperparameter Tuning**
   - [ ] Embedding dimension
   - [ ] Number of layers/heads
   - [ ] Learning rate
   - [ ] Regularization

5. **Evaluation Extended**
   - [ ] Test on different image encoders
   - [ ] Compare IDNet vs ViNet vs PixelNet metrics
   - [ ] Training time comparison

---

**Generated:** 2026-04-08  
**Notebook:** `PixelRec_Refactored.ipynb`
