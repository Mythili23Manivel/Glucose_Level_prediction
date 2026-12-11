# Multimodal Foundation Models and Small Generative Models for Postprandial Glucose Prediction and Safety Auditing on CGMacros

Reproducible code, deterministic participant-grouped cross-validation fold assignments, and evaluation outputs for **ICICF-2027 Paper ID 953** (*Participant-Level Evaluation and Safety Audit of Frozen Foundation and Small Generative Models for Postprandial Glucose Guidance*).

- **Repository URL:** https://github.com/Mythili23Manivel/Multimodal-Glucose-prediction
- **Summary & Audit Artifacts:** `ICICF2027_Final_Results_Summary.csv`, `ICICF2027_Final_Reviewer_Compliance.txt`, `ICICF2027_AI_Clinical_Safety_Assessment_30.csv` (strictly blinded AI-assisted 6-criterion safety evaluation; human clinician review remains separate and queued via `plot_data/human_rating_sample_blinded_v2.csv`), and `ICICF2027_AI_Clinical_Safety_Table.csv`.

## Repository Contents

### Core Pipeline & Benchmark Scripts
- `prep.py`: Extracts 30-minute pre-meal CGM trend features (`mean_glucose`, `last_glucose` $G_0$, `glucose_slope`), 2-hour post-meal peak glucose rise ($\Delta G$), and meal metadata from raw CGMacros participant CSVs.
- `features.py`: Extracts and caches frozen `CLIP ViT-B/32` (`512-d`) and `all-MiniLM-L6-v2` (`384-d`) embeddings.
- `extract_siglip.py`: Extracts and caches frozen `google/siglip-base-patch16-224` (`768-d`) embeddings.
- `run_pipeline_v2.py`: Applies data hygiene fixes (meal-type capitalization normalization; dropping 11 erroneous fiber logs $>100\text{ g}$, leaving 1,375 clean meals across 45 participants) and runs 5-fold outer / 4-fold inner participant-grouped nested cross-validation, zero-leakage stacked deployable pipeline, and 1,000-resample participant-cluster bootstrap intervals.
- `run_extension_experiments.py`: Evaluates raw tabular baselines (`9-d` and `12-d`), SigLIP comparison across all variants, and HbA1c clinical subgroup stratification (Healthy, Prediabetes, Type 2 Diabetes).
- `run_camera_ready_track1.py`: Runs camera-ready additions:
  - Exports exact participant-level and meal-level `GroupKFold` splits (`plot_data/participant_fold_assignments.csv`, `plot_data/meal_fold_assignments.csv`)
  - Condition B hypoglycemia root-cause audit (`plot_data/req4_cond_b_hypo_audit.csv`)
  - Standardized study breakfast verification & chronological expanding-window person-specific calibration (`plot_data/req5_personalization_results.csv`, `plot_data/req5_personalization_diffs.csv`)
  - PCA dimensionality reduction ($k \in \{8,16,32,64\}$) and 1-D OOF linear-probe tests for CLIP and SigLIP (`plot_data/req6_pca_linear_probe_results.csv`)
  - Out-of-fold tuned spike-alert operating points: Youden's $J$ and target specificity $\ge 0.70$ (`plot_data/req7_spike_operating_points.csv`)
  - Holm-Bonferroni and Benjamini-Hochberg FDR multiple-testing corrections across all paired bootstrap comparisons (`plot_data/req8_paired_multiple_testing.csv`)
  - Secondary target 2-hour positive trapezoidal incremental AUC (`iAUC` / `iAUC/120`), 233 overlap-excluded meal bias analysis, and $N=1,602$ sensitivity analysis (`plot_data/req9_*`)
- `run_camera_ready_vlm.py`: Direct zero-shot macronutrient estimation and downstream glucose prediction using `HuggingFaceTB/SmolVLM-500M-Instruct` on Outer Fold 1 (277 meals, 9 participants) vs. CLIP-Ridge and SigLIP-Ridge (`plot_data/req6_vlm_*`).
- `run_camera_ready_vlm_multifold.py`: Checkpoint-enabled multi-fold SmolVLM runner & aggregator that preserves Fold 1 results (`qint8`), runs remaining outer folds (`float32`), and aggregates completed-fold metrics (`plot_data/req6_vlm_multifold_*`).
- `run_camera_ready_gen_audit.py`: Checkpoint-enabled safety and grounding audit across balanced stratified test meals (`--n-per-stratum 3` -> 18 meals, 180 native `float32` outputs; configurable up to 60 meals) $\times$ 5 conditions (`A`, `B`, `C`, `D`, `D_template`) at full 512-token budget for `Qwen/Qwen2.5-0.5B-Instruct` and `Qwen/Qwen2.5-1.5B-Instruct`, exporting a 30-sample blinded sheet for clinician rating (`plot_data/human_rating_sample_blinded_v2.csv`).
- `app.py` & `index.html`: Offline-capable interactive conference demo (`http://localhost:8000/index.html`) serving all verified experiment CSVs via `/api/demo-data`, CGMacros meal photos via `/api/meal-image`, side-by-side Qwen2.5-0.5B/1.5B audit outputs, and manuscript figures.

## Quick Interactive Demo (Works Immediately With Repository CSVs)
```bash
python app.py
```
Then open `http://localhost:8000/index.html` (extract CGMacros locally to `data/meals_clean.csv` + `CGMacros_dateshifted365/` to display meal photographs alongside the verified model outputs).

## Setup & Reproduction

### 1. Environment
```bash
pip install -r requirements.txt
```
Set Hugging Face cache directory if using a secondary drive:
```powershell
$env:HF_HOME = 'D:\HF_CACHE'
```

### 2. Dataset
Download **CGMacros (v1.0.0)** from PhysioNet (`doi:10.13026/3z8q-x658`, Das et al., *Scientific Data* 2025, `doi:10.1038/s41597-025-05851-7`) and extract into `CGMacros_dateshifted365/CGMacros/`.

### 3. Deterministic Fold Assignments
Exact participant-grouped 5-fold assignments (`scikit-learn` `GroupKFold(n_splits=5)` on `participant_id`) are published in:
- [`plot_data/participant_fold_assignments.csv`](plot_data/participant_fold_assignments.csv) (45 participants, fold 1–5, baseline HbA1c, health group, meal count)
- [`plot_data/meal_fold_assignments.csv`](plot_data/meal_fold_assignments.csv) (all 1,375 clean meals)

### 4. Execution Order
```bash
python prep.py
python features.py
python extract_siglip.py
python run_pipeline_v2.py
python run_extension_experiments.py
python run_camera_ready_track1.py
python run_camera_ready_vlm.py
python run_camera_ready_gen_audit.py
```

## Ethical & Clinical Disclaimer
This repository contains research prototypes for secondary analysis of the public, de-identified CGMacros dataset (CC BY-NC-SA 4.0). Predictive models and generated text outputs are not medical advice and must never be used to adjust insulin or prescribed medications.
