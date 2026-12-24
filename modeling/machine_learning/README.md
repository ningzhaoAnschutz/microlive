# Machine Learning for Spot Detection

This folder contains the dataset curation, labeling, and leak-free cross-validation workflow for MicroLive's fluorescent spot colocalization classifier (`microlive/ml_spot_detection.py`).

## Folder Structure

```
machine_learning/
│
├── README.md                          # This file
├── Generate_Training_Crops.ipynb      # Step 1: Extract real trajectory crops
├── Human_Labeling_Tool.ipynb          # Step 2: Multi-annotator interactive labeling
├── ML_Tranining_Validation.ipynb      # Step 3: 5-fold CV training & strict OOF evaluation
│
└── training/
    ├── training_crops_human_selection/  # 120 unique unanimous human-consensus crops (69 pos, 51 neg)
    ├── human_selection_1.npy            # Annotator 1 labels (149 trajectories)
    ├── human_selection_2.npy            # Annotator 2 labels (149 trajectories)
    └── human_selection_3.npy            # Annotator 3 labels (149 trajectories)
```

The single authoritative production checkpoint is bundled inside the package at:
- `microlive/data/models/spot_detection_cnn.pth` (**496.5 KB**, `117,765` parameters total across 5 folds)

Legacy experimental datasets (`training_crops_real_data/`, `training_crops_simulated_data/`), legacy `.pth` weights, and zeroed `.npy` loss histories were archived to `__trash/` (they introduced negative-class white-noise shortcuts and duplicate-frame leakage).

## Architecture (`microlive/ml_spot_detection.py`)

`ParticleDetectionCNN` is a **5-fold D4-equivariant native-`11×11` CNN ensemble**:

1. **Preprocessing (`preprocess_crop`)**:
   - Sanitizes non-finite values and canonicalizes any variable GUI `crop_size` (`9×9`, `11×11`, `13×13`, `15×15`, `17×17`) to `11×11` via center-cropping (axes > 11) or edge-padding (axes < 11).
   - Builds a **2-channel scale-invariant `(2, 11, 11)` float32 tensor** (identical output for `[0, 1]` float and `[0, 255]` `uint8` inputs):
     - **Channel 0**: Local `11×11` min-max scaled patch in `[0, 1]`.
     - **Channel 1**: Affine-invariant robust annular Z-score (`median`/`MAD` over radius `r ∈ (2.3, 4.8]` px, clipped to `[-6, +12] / 6`), protecting against bright neighboring spots at crop edges.
2. **Per-Fold Backbone (`_SpotFoldNet`, `23,553` params × `5` folds)**:
   - `Conv2d(2→16, 3×3, pad=1) → BN → SiLU`
   - `Conv2d(16→32, 3×3, pad=1) → BN → SiLU`
   - `Conv2d(32→32, 3×3, pad=0) → BN → SiLU` (`11×11 → 9×9`)
   - `AdaptiveAvgPool2d(3×3) → Flatten(288) → Dropout(0.25) → Linear(288→32) → SiLU → Dropout(0.25) → Linear(32→1)`
3. **Exact D4 Symmetry & Calibration**:
   - `forward(x)` evaluates all 8 D4 dihedral symmetries (4 rotations × 2 reflections) and all 5 folds, averages logits, and applies a **single** `torch.sigmoid` to return calibrated probabilities in `[0.0, 1.0]`.
   - `predict_crops(model, list_crops, threshold=0.5, batch_size=256)` uses those probabilities directly (no double sigmoid).

## GUI Integration

MicroLive loads `microlive/data/models/spot_detection_cnn.pth` lazily in `microlive/imports.py` via `get_model_path()` (`microlive/utils/resources.py`):

- **Default threshold**: **`0.50`** (spinbox range **`0.05 – 0.99`** in `microlive/gui/app.py`, calibrated probability scale).
- **Lower threshold**: More permissive (higher recall for dim spots).
- **Higher threshold**: More stringent (higher precision).

## Verified Model Performance

### Human Consensus Ceiling (`149` trajectories, `3` annotators)
- Annotator 1: `70 / 149` positives
- Annotator 2: `83 / 149` positives
- Annotator 3: `95 / 149` positives
- Unanimous consensus: **`120 / 149`** (`69` positive, `51` negative; `29` ambiguous discarded)
- Leave-one-annotator-out agreement: **92.6%** (`89.6%–96.8%`)

### Strict Out-of-Fold 5-Fold Cross-Validation (`N = 120`, fixed `seed = 42`)

Each fold's weights were trained on an inner train split with D4 augmentation, `AdamW(lr=3e-3, weight_decay=1e-2)`, and `BCEWithLogitsLoss`, early-stopped on an inner stratified validation split. Outer held-out fold crops were never seen during training or epoch selection.

| Metric | Value (`threshold = 0.50`) |
| --- | --- |
| **Accuracy (Strict OOF)** | **94.2% (`113 / 120`)** |
| **Precision** | **95.6%** |
| **Recall** | **94.2%** |
| **F1 Score** | **0.949** |
| **ROC-AUC** | **0.9677** |
| **PR-AUC** | **0.9687** |
| **Brier Score** | **0.0488** |
| **Confusion Matrix** | `TP = 65, FP = 3, TN = 48, FN = 4` |
| **Probability Range** | **`[0.0000, 1.0000]`** (pos mean `0.951`, neg mean `0.063`) |
| **Accuracy Swing (`t ∈ [0.30, 0.70]`)** | **0.83%** (`94.2% – 95.0%`) |
| **D4 Symmetry Flips (`960` transforms)** | **`0 / 960`** (`max |Δp| = 0.00e+00`) |
| **Fold-by-Fold Held-Out Accuracy** | `91.7%, 95.8%, 87.5%, 95.8%, 100.0%` |
| **Checkpoint Size** | **`496.5 KB`** (`508,447` bytes; `16.7×` smaller than legacy `8.47 MB`) |

> **Validation Caveats:** `StratifiedKFold` splits across the 120 unanimous trajectory crops; historical per-cell and per-movie source IDs were not archived alongside those PNGs, so cell/movie-level group independence is unverified. Ensemble outputs are `torch.sigmoid(mean_logits)` evaluated by proper scoring (OOF Brier score `0.0488`) without post-hoc temperature or Platt recalibration.

## Quick Usage

```python
from microlive import ml_spot_detection as ML
from microlive.utils.resources import get_model_path

model = ML.ParticleDetectionCNN()
ML.load_model(model, get_model_path())

flags, probabilities = ML.predict_crops(model, crops, threshold=0.50)
```

To reproduce training and evaluation, run `ML_Tranining_Validation.ipynb` (set `RETRAIN_MODELS = True` to retrain and overwrite `../../microlive/data/models/spot_detection_cnn.pth` in ~80s on CPU).
