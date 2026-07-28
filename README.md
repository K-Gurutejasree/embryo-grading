# Embryo Grading using AI

Multi-class U-Net (ResNet34 encoder) segmentation model that grades embryo
fragmentation from microscope images — originally built and trained in
Google Colab, restructured here to run locally in VS Code.

## Project structure

```
embryo-grading/
├── data/                    # put your extracted dataset here (train/valid/test) — gitignored
├── models/                  # trained weights (best.pth / last.pth) — gitignored
├── src/
│   ├── dataset.py           # EmbryoDataset + augmentation transform
│   ├── train.py             # training loop (extract zip, train, save weights)
│   └── predict.py           # load weights, run inference, fragmentation % + grade
├── app.py                   # Streamlit UI — upload an image, get grade instantly
├── requirements.txt
└── .gitignore
```

## Setup (VS Code / local machine)

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## 1. Add your dataset

Download your Roboflow export zip (`Embryo_Grading_using_AI.v1i.png-mask-semantic.zip`)
and either:

- Unzip it manually so you get `data/dataset/train`, `data/dataset/valid`, `data/dataset/test`, or
- Let the script unzip it for you:

```bash
python src/train.py --zip_path path/to/Embryo_Grading_using_AI.v1i.png-mask-semantic.zip --data_root data/dataset
```

## 2. Train

```bash
python src/train.py --data_root data/dataset --epochs 15 --start_epoch 8
```

This mirrors the original Colab loop (`for epoch in range(8, 15)`), same model
(`smp.Unet`, resnet34, 3 classes), same loss (`CrossEntropyLoss`), same IoU metric.

Two checkpoints are saved to `models/`:
- `best.pth` — weights from the epoch with the highest validation IoU (like YOLO's `best.pt`)
- `last.pth` — weights from the final epoch

## 3. Predict / grade a new image

```bash
python src/predict.py --weights models/best.pth --image path/to/8_cell_00033.jpg
```

Prints the fragmentation percentage and grade (`GOOD` / `MODERATE` / `POOR`) and
shows the original image, segmentation mask, and fragment mask side by side.

## 4. Run the web UI (Streamlit)

Place your trained weights at `models/best.pth` (download it from wherever you
trained — Colab, Kaggle, etc. — and put it in this folder), then run:

```bash
streamlit run app.py
```

This opens a browser tab where you can:
- Upload an embryo image (`.jpg`/`.png`)
- See the original image, segmentation mask, and fragment mask side by side
- Get the fragmentation % and grade (GOOD / MODERATE / POOR) instantly

If your weights file is somewhere else, use the "Path to trained weights" box
in the sidebar to point at it — no code changes needed.

## Notes on what changed vs. the Colab notebook

Only environment-specific pieces were swapped out — **no model, loss, training loop,
or grading logic was modified**:

- `google.colab.files.upload()` / `files.download()` → local file paths via `argparse`
- `!pip install ...` → `requirements.txt`
- Hardcoded `/content/...` paths → configurable `data/`, `models/` paths
- Notebook cells → three importable modules (`dataset.py`, `train.py`, `predict.py`)
- Added `app.py`, a Streamlit UI on top of `predict.py`'s existing `segment_image`,
  `fragmentation_percent`, and `grade_embryo` functions — no grading logic duplicated
  or changed, it's the exact same code with a browser front end.
