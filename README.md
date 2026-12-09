# HCNM Research Console

Light-themed Streamlit dashboard for the existing UIUC-Sports implementation in `hcnm_model_uiuc_final.py`. It keeps the frozen torchvision ViT-B/16 feature extractor and HCNM V4/IT inference code; it does not replace them with a generic image classifier. The app uses the added `UncertaintyAwareHCNM` variant, which estimates support-set consistency and uses it to weight V4-to-IT connections. It reports an uncalibrated uncertainty indicator alongside the top three candidate classes. Held-out evaluation compares the variant to baseline HCNM for Top-1 and Top-3 Accuracy. An uploaded image has no measurable accuracy without a known label.

## What the repository contains

- `hcnm_model_uiuc_final.py`: ViT-B/16 feature extraction and the HCNM implementation (RPN clustering, adaptive scale, and coupled V4/IT fields).
- `uiuc_vit_features.npz`: cached 768-dimensional train and test embeddings with integer labels.
- `UIUC-Sports/train` and `UIUC-Sports/test`: the image folders used by torchvision `ImageFolder`.
- No serialized HCNM checkpoint or saved evaluation report was present. HCNM is fitted from support embeddings at app startup. The app uses the benchmark's deterministic seed-1000, five-images-per-class support episode. This is a fit of the existing HCNM algorithm, not a checkpoint load.

The original `HCNM` remains the binary-connection baseline. `UncertaintyAwareHCNM` is implemented in the same file and reweights V4-to-IT connections using median pairwise cosine dispersion across support examples. Its bounded uncertainty indicator combines activation/distance margin, support reliability, and prototype distance. The indicator is not calibrated and is not a probability. The dashboard labels IT activations as raw scores. The model API does not expose per-step V4 states or the adaptive-scale trace; the visualization page identifies those gaps and shows only actual outputs that are exposed.

## Setup

Use Python 3.10–3.12 in a virtual environment. Install a PyTorch/torchvision build appropriate for your CPU or CUDA setup from the official PyTorch installation selector if the default pip build is unsuitable, then install the remaining dependencies:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The first model load needs the pretrained torchvision ViT-B/16 weights. If they are not in the Torch cache, torchvision downloads them once. Ensure network access for this first load. The dataset feature archive alone is not the ViT model weights.

## Run

From the project root:

```powershell
streamlit run app.py
```

Streamlit prints a local URL (normally `http://localhost:8501`). In **Classify image**, upload JPG/JPEG/PNG and select **Run HCNM prediction**. **Performance** compares baseline and uncertainty-aware HCNM on the cached original test embeddings when requested. It reports one fixed five-shot episode; it should not be conflated with a ten-episode average. The cached test split is used only for reporting, not to select uncertainty weights or thresholds.

## Data and labels

The app discovers category names from the sorted `UIUC-Sports/train` folders, matching torchvision `ImageFolder`'s class-to-index convention. It reads real split counts and samples from the train/test folders. The current workspace has no validation directory.

Expected project layout:

```text
app.py
utils.py
hcnm_model_uiuc_final.py
uiuc_vit_features.npz
UIUC-Sports/
  train/<category>/*.{jpg,jpeg,png}
  test/<category>/*.{jpg,jpeg,png}
```

## Archive packages (GitHub-friendly)

- `UIUC-Sports.zip` (~15.7 MB): Zipped `UIUC-Sports/train` and `UIUC-Sports/test` dataset (1,579 JPEG images, resized to max 224 px to fit GitHub's 25 MB web upload limit). Unzip it into the project root so `UIUC-Sports/` sits beside `app.py` before running Streamlit:
  ```bash
  unzip UIUC-Sports.zip
  ```
- `hcnm_FINAL_under25mb.zip` (~21.2 MB): Complete, self-contained project archive containing all source code, `requirements.txt`, `uiuc_vit_features.npz`, `UIUC-Sports/` (1,579 resized dataset images), documentation (`README.md`, `HCNM_Viva_Guide_and_Math_Reference.html`), and `deliver/HCNM_Project_Review_Detailed.pptx`, with redundant `venv/`, cache files, and duplicate dataset archives removed.
