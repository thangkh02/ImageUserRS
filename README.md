# PixelRec

Implementation workspace for training and benchmarking recommendation models on raw image signals.

## 1. Project structure

```text
.
├── code/
│   ├── IDNet/
│   ├── PixelNet/
│   ├── ViNet/
│   ├── overall/
│   ├── generate_lmdb.py
│   └── main.py
├── dataset/
│   ├── statistics/
│   └── LICENSE
├── requirements.txt
└── README.md
```

## 2. Environment

Recommended baseline environment:

- Python 3.9.7
- PyTorch 1.10.2
- CUDA Toolkit 11.2.1

Install dependencies:

```bash
pip install -r requirements.txt
```

## 3. Dataset

Download sources:

- Interaction data: <https://drive.google.com/drive/folders/1vR1lgQUZCy1cuhzPkM2q7AsdYRP43feQ?usp=drive_link>
- Item information: <https://drive.google.com/drive/folders/1rXBM-zi5sSdLHNshXWtGgVReWLuYNgDB?usp=drive_link>
- Cover images: <https://drive.google.com/file/d/17V70KN6UOAdphNEc0wXlocFwgmI7hVOo/view?usp=drive_link>
- Extracted features:
  - Text: <https://drive.google.com/file/d/1t1ZknzSY-8KxhhfTWMORh66BOdV7qmCj/view?usp=drive_link>
  - Image: <https://drive.google.com/file/d/12VW6o5AToMFWLbSILi5_c6tlSXS43qm6/view?usp=drive_link>
- PixelRec50K sample: <https://drive.google.com/drive/folders/1bQPgM-6yAnzcD0jKBoUUheA9LL5xnCHG?usp=drive_link>
- Pixel200K integrated package: <https://drive.google.com/file/d/1fu0tqCmmXkte5PAsyMo0DQrDS0zofTLH/view?usp=drive_link>

Dataset overview:

<div align="center">
  <img src="https://github.com/westlake-repl/PixelRec/blob/main/dataset/overview.png" alt="PixelRec dataset overview" />
</div>

## 4. Data preparation

1. Download interactions and image files.
1. Place files into your local data directory.
1. Build LMDB from image files:

```bash
cd code
python generate_lmdb.py
```

If your paths differ from defaults, update related path fields in:

- `code/generate_lmdb.py`
- Config files in `code/ViNet/` and `code/overall/`

## 5. Run experiments

From `code/`:

### IDNet example (SASRec, single GPU)

```bash
python main.py --device 0 --config_file IDNet/sasrec.yaml overall/ID.yaml
```

### PixelNet example (SASRec + ViT, 4 GPUs)

```bash
python main.py --device 0,1,2,3 --config_file PixelNet/sasrec.yaml overall/ViT.yaml
```

### ViNet example (VBPR, single GPU)

```bash
python main.py --device 0 --config_file ViNet/vbpr.yaml
```

To switch models/encoders, change the corresponding YAML files under:

- `code/IDNet/`
- `code/PixelNet/`
- `code/ViNet/`
- `code/overall/`

## 6. Hyperparameter search space

- Embedding size: `[128, 512, 1024, 2048, 4096, 8192]`
- Learning rate: `[1e-6, 5e-5, ..., 1e-3]`
- Weight decay: `[0, 0.01, 0.1]`
- Batch size: `[64, 128, 256, 512, 1024]`

## 7. Citation

If this dataset or codebase helps your research, cite:

```bibtex
@article{cheng2023image,
  title={An Image Dataset for Benchmarking Recommender Systems with Raw Pixels},
  author={Cheng, Yu and Pan, Yunzhu and Zhang, Jiaqi and Ni, Yongxin and Sun, Aixin and Yuan, Fajie},
  journal={arXiv preprint arXiv:2309.06789},
  year={2023}
}
```

## 8. License

- Repository code: MIT (see `LICENSE`)
- Dataset terms: see `dataset/LICENSE`
