# MicroLive Simulation Validation Report

**Generated:** 2026-12-24 19:58:12  
**Status:** ✅ ALL PASS

---

## Summary

| Passed | Failed | Skipped | Total |
| :---: | :---: | :---: | :---: |
| 9 | 0 | 0 | 9 |

---

## Simulation Parameters

### Image Configuration

| Parameter | Value |
| :--- | :---: |
| Dimensions | 3D |
| Size (YX) | [512, 512] |
| Z Slices | 10 |
| Voxel Size (YX) | 130.0 nm |
| Voxel Size (Z) | 300.0 nm |

### Simulation Timing

| Parameter | Value |
| :--- | :---: |
| Total time | 600 s |
| Frame rate | 5 s/frame |
| Total frames | 120 |

### Noise Configuration (Per-Channel)

| Channel | Noise Std |
| :---: | :---: |
| Ch 0 | 300.0 |
| Ch 1 | 300.0 |
| Ch 2 | 300.0 |

### Spot Properties

| Parameter | Value |
| :--- | :---: |
| SNR Mean | 3.5 |
| SNR Std | 1.0 |
| SNR Range | [0.5, 5.0] |
| Size Mean | 1.5 px |

### Motion

| Parameter | Value |
| :--- | :---: |
| Diffusion Coefficient | 0.05 px²/frame |
| Confinement | cell |

### Cell Geometry

| Parameter | Value |
| :--- | :---: |
| Number of Cells | 1 |
| Layout | single |
| Cell Diameter (YX) | [350, 350] px |
| Nucleus Enabled | Yes |

---

## Test Results

### Ground Truth Quality

**Status:** ✅ PASS

*Validates that the simulation correctly generates ground truth data. Checks that fewer than 10% of particles are assigned to background, all cells contain particles, and the measured SNR matches the configured value within tolerance.*

---

### Colocalization

**Status:** ✅ PASS

*Verifies that channel colocalization probabilities are correctly implemented. For each spot in Channel 0, checks that the fraction with co-localized signal in Channel 1 and Channel 2 matches the configured probabilities (≤25% absolute error).*

- Ch1 coloc: 76.0% (config: 80.0%)
- Ch2 coloc: 66.0% (config: 60.0%)

---

### Photobleaching

**Status:** ✅ PASS

*Tests recovery of photobleaching final retained intensity from simulated images. Fits an exponential decay to mean intensity over time for each channel and compares the recovered final retained intensity exp(-k*T) to the configured value (≤0.10 absolute retained-intensity error threshold).*

| Channel | Config k | Measured k | Config retained | Measured retained | Abs retained error |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 0.000370 | 0.000300 | 0.802 | 0.836 | 0.034 |
| 1 | 0.000600 | 0.000476 | 0.700 | 0.753 | 0.053 |
| 2 | 0.000718 | 0.000660 | 0.652 | 0.675 | 0.023 |

---

### Spot Detection

**Status:** ✅ PASS

*Evaluates spot detection accuracy using MicroLive automatic thresholding. Measures ground truth recall (≥80%), mean matched position error (≤2.5 px), and precision (≥2%) using a 5-pixel matching radius.*

- Recall (true positive rate, frame 60): 94.0%
- Precision: 3.22%
- F1: 6.23%
- Mean matched XY error: 0.55 px
- Ground truth: 50
- Detected: 1460

*Multi-frame raw 3D candidate diagnostics (pre-tracking LoG maxima):*

| Frame | GT | Detected | Matched | Recall | Precision | F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 8 | 1499 | 8 | 100.0% | 0.53% | 1.06% |
| 30 | 43 | 1444 | 41 | 95.3% | 2.84% | 5.51% |
| 60 | 50 | 1460 | 47 | 94.0% | 3.22% | 6.23% |
| 90 | 44 | 1503 | 43 | 97.7% | 2.86% | 5.56% |
| 119 | 3 | 1489 | 3 | 100.0% | 0.20% | 0.40% |

---

### Position Accuracy

**Status:** ✅ PASS

*Assesses tracking position accuracy by matching tracked spots to ground truth. Reports mean and median position error in pixels for matched spots. Uses min_length_trajectory=15 and memory=0 for realistic tracking parameters.*

- Mean position error: 0.39 px
- Tracked spots: 298

---

### Compartment Assignment

**Status:** ✅ PASS

*Validates that tracked spots are correctly assigned to nucleus or cytosol using frame-wise 1-to-1 matching against ground truth (no GT row reuse). Requires ≥10 matched tracked spots and ≥75% conditional compartment accuracy; all-movie GT recall and precision are reported alongside accuracy.*

- Conditional compartment accuracy: 93.7%
- Correct: 1277/1363
- GT recall (vs 4532 all-movie Ch0 rows): 30.1%
- Precision: 100.0%

---

### MSD Recovery

**Status:** ✅ PASS

*Tests diffusion coefficient (D) recovery from Mean Squared Displacement analysis. Runs tracking on photobleaching-corrected images, then calculates MSD using trackpy. Uses unique particle IDs (cell_id + particle) for multi-cell scenarios. Compares measured D (µm²/s) to configured value (≤50% error threshold).*

- Tracking channel: Ch 0
- Config D: 0.000169 µm²/s
- Measured D: 0.000141 µm²/s
- Measured D (px): 0.008332 px²/s
- Linear fit R²: 0.9901
- Error: 16.7%
- Particles tracked: 28

---

### Colocalization Recovery

**Status:** ✅ PASS

*Tests ML-based colocalization detection between channels. For each trajectory-averaged Ch0 crop, uses the CNN classifier (threshold=0.50) to detect colocalized signal in Ch1 and Ch2. Compares measured colocalization percentages against target probabilities (ground truth when available, otherwise config; ≤25% absolute error threshold).*

- ML Threshold: 0.5
- Spots analyzed: 28
- Target source: config

| Channel | Target | ML Recovery | Error |
| :---: | :---: | :---: | :---: |
| Ch1 | 80.0% | 82.1% | 2.1% |
| Ch2 | 60.0% | 67.9% | 7.9% |

---

### GUI Syntax

**Status:** ✅ PASS

*Validates that the MicroLive GUI module compiles without syntax errors. Checks: (1) Python syntax validation using in-memory compile(), (2) module spec validation using importlib, and (3) core package import verification. Reports file size and line count for the GUI module.*

- File: app.py
- Lines of code: 23,397
- File size: 1,144,389 bytes
- Syntax OK: ✅
- Package import OK: ✅

---
