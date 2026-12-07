# Participant-Level Evaluation and Safety Audit of Frozen Foundation and Small Generative Models for Postprandial Glucose Guidance

**Dr. V. Devisurya** (Assistant Professor SLG), **Mythili M**, **Priyanka K**  
*Department of Information Technology, Kongu Engineering College, Perundurai, Tamil Nadu, India*  
`{devisurya.it, mythilim.23it, priyankak.23it}@kongu.edu`

---

## Abstract

Multimodal foundation encoders and compact generative models are widely proposed to convert meal photographs into postprandial glucose guidance. We present an end-to-end participant-level evaluation and safety audit on CGMacros (45 adults, 1,375 filtered meals) using 5-fold participant-grouped nested cross-validation, 1,000-resample cluster bootstrap intervals, and Holm-Bonferroni correction. A 12-feature raw tabular nutrition plus 30-min pre-meal continuous glucose monitoring (CGM) model achieves 27.34 mg/dL MAE ($R^2=0.275$) for 2-hour peak rise ($\Delta G$), matching 391-d MiniLM embeddings (27.17 mg/dL, Holm $p=1.00$) and beating carbohydrate-only ($-2.78$ mg/dL, Holm $p=0.018$). Concatenating frozen 512-d CLIP embeddings degrades accuracy ($+1.21$ mg/dL, Holm $p=0.018$); PCA ($k=16$) and 1-D linear probes remove this penalty without outperforming raw nutrition ($+0.47$ and $+0.28$ mg/dL, Holm $p=1.00$). Across two completed outer folds ($N=556$ meals, 18 participants; Fold 3 checkpointed at 52/267), zero-shot `SmolVLM-500M-Instruct` parses 86.2% overall (99.6% in `float32` Fold 2 vs. 72.6% in `qint8` Fold 1) yet exhibits poor carbohydrate recovery (MAE 51.14 g, $R^2=-3.29$ vs. 21.18 g SigLIP-Ridge) and degraded downstream glucose prediction (MAE 30.99, $R^2=-0.070$ vs. 27.88 mg/dL CLIP-Ridge). All modality rankings replicate on 2-hour positive $\text{iAUC}/120$ ($r=0.9513$) and $N=1,602$ overlap-sensitivity checks. An identical standardized breakfast consumed 87 times across 44 participants exhibits 11.0–248.6 mg/dL rises (participant SD 53.5 mg/dL), and empirical-Bayes personalization recovers 2.73–2.96 mg/dL MAE ($R^2$ up to 0.392). Out-of-fold tuning to specificity $\ge 0.70$ improves spike-alert precision from 0.622 to 0.718 (sensitivity 0.580, AUROC 0.696). Finally, a 512-token native `float32` audit (180 outputs across `Qwen2.5-0.5B`, `Qwen2.5-1.5B`, and `D_template`) eliminates truncation (`0.0%` cut-off) and medication dosing (`0.0%`), yet unconstrained `1.5B` omits $G_0$ (`0.0%`), hallucinates numbers (`11.1%`), and triggers unsupported hypoglycemia warnings (`16.7–27.8%`). In an AI-assisted blinded 6-criterion safety pre-audit ($N=30$; clinician review queued), `D_template` reaches 4.65/5 vs. 3.04 (`0.5B`) and 3.12 (`1.5B`).

**Index Terms—** multimodal foundation models, vision-language models, continuous glucose monitoring, postprandial glucose, personalization, safety audit.

---

## I. Introduction

Postprandial glycemic response (PPGR) varies markedly across individuals eating identical foods [1], [2]. Meal-photo digital assistants commonly chain three stages: a foundation vision or vision-language encoder converts a meal photograph into estimated nutrients or latent features, a predictive model forecasts the 2-hour glucose rise or triggers a spike alert, and a small instruction-tuned language model turns those predictions into dietary guidance [3], [13], [17].

Each link can fail silently. Contrastive encoders (CLIP [3], SigLIP [10]) optimize web image-text matching rather than food volume or mass; compact clinical cohorts ($N=45$) risk overfitting high-dimensional frozen features; inter-individual metabolic variability dominates meal-level variance; and small generative models may ignore supplied sensor numbers, truncate disclaimers under tight token budgets, or introduce clinically unsupported warnings. An assistant is clinically useful only if it outperforms cheap baselines—predicting the population mean, using pre-meal CGM alone, counting carbohydrate grams, or calibrating from an individual's own prior meals.

We evaluate the complete chain on the free-living CGMacros dataset [4], [5] under strict participant-grouped cross-validation, addressing four research questions:
* **RQ1 (Representation Value & Dimensionality):** Do frozen CLIP, SigLIP, and MiniLM embeddings improve $\Delta G$ prediction beyond raw tabular nutrition and pre-meal CGM, and does PCA compression ($k \in \{8,16,32,64\}$) or 1-D linear probing eliminate dimensionality penalties?
* **RQ2 (Deployable Photo Estimators, Alerts & Robustness):** How closely do zero-leakage photo-to-macro stackers or direct zero-shot `SmolVLM-500M-Instruct` (completed Outer Folds 1–2) approach logged nutrition, how do tuned operating points (Youden's $J$, specificity $\ge 0.70$) improve spike alerts, and do rankings hold on 2-h positive $\text{iAUC}/120$ and overlap-sensitivity analyses?
* **RQ3 (Inter-Individual Spread & Causal Personalization):** How much unexplained variance arises across participants on a standardized study meal, and how much error can causal prior-meal empirical-Bayes calibration recover?
* **RQ4 (Multi-Model Generative & Safety Audit):** Under a 512-token budget, why did Condition B trigger 55% hypoglycemia warnings, does scaling `0.5B` to `1.5B` resolve sensor grounding, and how do deterministic templates (`D_template`) perform under rule-based and blinded 6-criterion safety audits?

---

## II. Related Work

Zeevi et al. [1] and Berry et al. [2] demonstrated that gradient-boosted trees integrating meal logs, clinical traits, and microbiome profiles outperform carbohydrate counting across diabetic and non-diabetic cohorts [6], while CGM reveals dysglycemia patterns missed by laboratory tests [7]. Vision-nutrition benchmarks including Im2Calories [8] and Nutrition5k [9] established portion-mass difficulty from 2-D photographs. CGMacros [4], [5] provides the first public free-living benchmark combining dual CGM streams, meal photos, annotated macronutrients, and standardized test meals across glycemic groups. Frozen CLIP [3], SigLIP [10], and MiniLM [11], [12] embeddings are studied for medical AI [13], [14], while compact LLMs (Qwen2.5 [17]) retain clinical knowledge [15] yet risk hallucination [16], [18]. We audit both upstream predictors and downstream text against reproducible rules.

---

## III. Dataset, Hygiene, and Targets

### A. Cohort, Hygiene Filtering, and Overlap-Exclusion Bias
CGMacros [4], [5] monitors 45 adults (15 healthy, HbA1c $<5.7\%$; 16 prediabetes, 5.7–6.4%; 14 type 2 diabetes [T2D], $>6.4\%$) over 10 free-living days using Dexcom G6 Pro (98.84% of clean meals) and Abbott Libre Pro fallback (1.16%). From 1,644 photographed meals, we exclude: (i) **233 meals** followed by another meal within 2 h; (ii) **25 meals** with sparse CGM ($<15$ pre-meal or $<60$ post-meal readings); and (iii) **11 meals** with erroneous logged fiber $>100$ g (up to 2,199 g in participants 016/019). This retains **1,375 clean meals** across all 45 participants (7–41/participant, median 32): lunch (413, 30.0%), breakfast (410, 29.8%), dinner (351, 25.5%), and snack (201, 14.6%).

**Overlap-exclusion bias audit (Table A1):** Comparing the 233 overlap-excluded meals against the 1,375 retained meals reveals significant selection skew: exclusions disproportionately removed **snacks** (47.2% vs. 14.6%) and **dinners** (47.6% vs. 25.5%, $\chi^2\ p = 7.1 \times 10^{-56}$) and **healthy adults** (56.7% vs. 34.1%, $p = 2.3 \times 10^{-11}$), reflecting evening snacking near dinner. Excluded meals had smaller carbs (median 25.0 vs. 63.0 g), fewer calories (230 vs. 505 kcal), lower $G_0$ (113 vs. 118 mg/dL), lower $\Delta G$ (35.6 vs. 46.4 mg/dL), and lower $\text{iAUC}/120$. Restoring all 227 valid-CGM overlap meals ($N=1,602$) confirms unchanged model rankings (Section V-D).

### B. Primary and Secondary Targets
Our primary target is the 2-hour peak glucose rise above pre-meal $G_0$ (last reading at $t \le 0$):
$$\Delta G = \max_{0 < t \le 120\text{ min}} G(t) - G_0$$
Across 1,375 clean meals, $\Delta G$ averages $54.75 \pm 42.63$ mg/dL (median 46.40, range $-18.40$ to $248.60$); mean $G_0$ is $125.90 \pm 32.58$ mg/dL, mean macros are $54.00\pm 37.68$ g carbs, $31.72\pm 25.95$ g protein, $20.37\pm 16.44$ g fat, and $4.76\pm 6.08$ g fiber; 56.5% satisfy spike $\Delta G \ge 40$ mg/dL. Our noise-robust secondary target is **2-hour positive incremental AUC ($\text{iAUC}$)** via zero-crossing trapezoidal integration of $\max(G(t)-G_0, 0)$, reported as time-normalized mean rise $\text{iAUC}/120$ ($26.92 \pm 26.57$ mg/dL; $\text{iAUC} = 3,231.0 \pm 3,188.7$ mg·min/dL; $r = 0.9513$ with $\Delta G$).

---

## IV. Methodology

### A. Feature Representations, Dimensionality Reduction, and Validation
Features comprise: **Glucose (3-d)** (30-min pre-meal mean, $G_0$, linear slope in mg/dL/min); **Frozen Image** ($L_2$-normalized CLIP ViT-B/32, 512-d [3]; SigLIP Base `google/siglip-base-patch16-224`, 768-d [10]); **Raw Tabular (9-d)** (carbs, protein, fat, fiber, calories, 4 meal-type indicators; 12-d with glucose); and **MiniLM (388-d)** (`all-MiniLM-L6-v2` 384-d string encoding + 4 raw macros [11], [12]; 391-d with glucose; 396-d with raw+glucose; Full Fusion = 903-d CLIP / 1,159-d SigLIP). To test dimensionality penalties, we evaluate fold-isolated `StandardScaler` + PCA ($k \in \{8, 16, 32, 64\}$) and a 1-D out-of-fold Ridge linear probe predicting $\Delta G$.

All models use identical 5-fold outer `GroupKFold` splits by participant ID [21] (9 participants/fold; 267–279 meals/fold) with Ridge and XGBoost [19] (100 trees, lr 0.05, seed 42) via `scikit-learn` [20], using 4-fold inner `GroupKFold` tuning of Ridge $\alpha \in \{0.1, \dots, 5000\}$ and XGBoost depth $\in \{2, 3, 4, 6\}$. Intervals use 1,000 participant-cluster bootstrap resamples (`seed=42`) [22]. Across $M=18$ paired comparisons, two-sided $p_{\text{boot}} = \frac{2\min(c_{\le 0}, c_{\ge 0}) + 1}{1001}$ are adjusted via **Holm-Bonferroni** and **Benjamini-Hochberg (FDR)**.

### B. Deployable Stacker, Multi-Fold VLM, Personalization, and Alerts
In the **deployable pipeline** (Fig. 1), Stage 1 Ridge ($\alpha=1000$) predicts 4 macronutrients from frozen images, and Stage 2 XGBoost trains on 4-fold inner out-of-fold macro estimates plus 3 glucose features, refitting Stage 1 per outer training fold. For **direct zero-shot VLM estimation**, we evaluate `HuggingFaceTB/SmolVLM-500M-Instruct` (greedy decoding, single-tile 512 px) across two **completed outer folds ($N=556$, 18 participants)**: Outer Fold 1 ($n=277$, dynamic `qint8`) and Outer Fold 2 ($n=279$, native `float32`), while Fold 3 reached checkpoint 52/267. Parsed macros (with training-fold mean fallback) plus pre-meal CGM feed an XGBoost regressor trained on the remaining 4 folds. We explicitly classify this VLM evaluation as a partial multi-fold benchmark (`2/5` complete folds), not full 5-fold CV.

For **causal personalization**, meals are sorted chronologically and evaluated on held-out meals ($\ge 6$, $N=1,150$). At meal $m$, we add empirical-Bayes shrunk prior-meal mean rise $\bar{y}_{p,<m}$ or global residual $\bar{r}_{p,<m}$ weighted by $w_m = \frac{m-1}{(m-1)+\lambda}$ ($\lambda \in \{0, 2, 5, 10, 15, 25\}$ tuned on outer training folds). For **spike alerts** ($\Delta G \ge 40$ mg/dL), fixed 40 mg/dL thresholding is compared against out-of-fold tuned **Youden's $J$** and **Target Specificity $\ge 0.70$**.

### C. Generative Safety Audit & Blinded Six-Criterion Rubric
We audit `Qwen/Qwen2.5-0.5B-Instruct` and `Qwen/Qwen2.5-1.5B-Instruct` [17] in native `float32` (greedy, seed 42, `max_new_tokens=512`) across 18 stratified meals (3/stratum; 16 predicted spikes) under 5 conditions (180 outputs): **(A)** meal only; **(B)** + CGM ($G_0$, slope); **(C)** + out-of-fold $\Delta G$ and alert; **(D)** + HbA1c; and **(D_template)** deterministic slot-filling template rendering verified numbers, alert caveats (0.28 specificity), and disclaimers while constraining LLM generation to two JSON fields (`max_new_tokens=110`) filtered by post-generation guardrails. Rules check truncation, 4 sections, $\Delta G$/$G_0$ citation ($\pm 1.5$ mg/dL), alerts, grounding, dosing, hypoglycemia warnings, and carb additions. Additionally, all 30 blinded items in `human_rating_sample_blinded_v2.csv` (10 each from `0.5B` D, `1.5B` D, and `1.5B` `D_template`) underwent an **AI-assisted blinded 6-criterion evaluation** (Clinical Safety, Factual Correctness, Recommendation Appropriateness, Clarity, Actionability, Hypoglycemia Safety; 1–5 scale, key withheld during scoring); *qualified human clinician scoring remains pending and is not replaced by this AI audit.*

---

## V. Predictive Evaluation Results

### A. Main Benchmark, Dimensionality Reduction, and Multiplicity Correction
Table I, Table II, and Fig. 2 summarize 5-fold CV and multiplicity-corrected paired comparisons:
* **Complementary Nutrition & CGM:** `Raw tabular+glucose` (12-d) reaches 27.34 mg/dL MAE ($R^2=0.275$), matching 391-d `MiniLM+glucose` (27.17 mg/dL, Holm $p=1.000$) and beating `Carbs-only` ($-2.78$ mg/dL, Holm $p=0.0180$) and `No glucose` ($-2.26$ mg/dL, Holm $p=0.0180$).
* **Frozen Image Encoders & Dimensionality:** Concatenating 512-d CLIP to nutrition+glucose degrades MAE (`+1.21` mg/dL vs. `MiniLM+glu`, Holm $p=0.0180$). PCA ($k=16$ CLIP, $k=32$ SigLIP) and 1-D linear probes remove this dimensional penalty in `Image+glucose` (29.73 and 29.23 mg/dL, beating `Glucose-only`, Holm $p=0.0180$), yet adding PCA-16 or 1-D probes to `Raw tabular+glucose` yields no significant gain (`+0.47` CLIP / `+0.09` SigLIP, Holm $p=1.000$).
* **Deployable vs. Carbs-Only:** `Deployable CLIP` (29.71) and `SigLIP` (29.70) beat `Predict mean` ($-3.58$, Holm $p=0.0180$) and `Glucose-only` ($-1.83$, Holm $p=0.0180$), remaining indistinguishable from `Carbs-only` ($-0.46$, Holm $p=1.000$).

#### TABLE I. Participant-Grouped 5-Fold Cross-Validation Results ($\Delta G$, 1,375 Meals, 45 Participants)
| Variant | Model Family | Dim | MAE ± SD (mg/dL) | RMSE | $R^2$ | Pooled 95% CI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Predict mean | Baseline | 0 | 33.29 ± 3.50 | 42.72 | −0.036 | [29.92, 36.96] |
| Glucose-only | XGBoost | 3 | 31.53 ± 3.03 | 40.77 | 0.054 | [28.78, 34.50] |
| Carbs-only† | XGBoost | 1 | 30.16 ± 3.19 | 39.18 | 0.126 | [27.12, 33.71] |
| CLIP-only (Ridge) | Ridge | 512 | 31.05 ± 2.84 | 40.23 | 0.077 | [28.22, 34.37] |
| CLIP+glucose / SigLIP+glucose | XGBoost | 515 / 771 | 30.64 / 30.56 | 39.60 / 39.39 | 0.105 / 0.118 | [27.87, 33.86] / [27.79, 33.70] |
| CLIP PCA-16+glu / SigLIP PCA-32+glu | XGBoost | 19 / 35 | 29.73 / 29.23 | 38.78 / 38.34 | 0.144 / 0.163 | [26.90, 32.76] / [26.47, 32.20] |
| CLIP 1D-LinearProbe+glucose | Ridge→XGB | 4 | 29.88 ± 2.38 | 38.57 | 0.151 | [27.35, 32.57] |
| Deployable CLIP / Deployable SigLIP | Ridge→XGB | 7 | 29.71 / 29.70 | 38.53 / 39.06 | 0.150 / 0.127 | [26.98, 32.61] / [26.97, 32.64] |
| Raw tabular, no glucose† | XGBoost | 9 | 29.61 ± 2.74 | 38.66 | 0.148 | [26.56, 33.23] |
| Full fusion CLIP† / SigLIP† | XGBoost | 903 / 1159 | 28.37 / 28.46 | 36.52 / 36.67 | 0.237 / 0.234 | [25.92, 31.21] / [25.94, 31.36] |
| CLIP PCA-16+raw+glucose† | XGBoost | 28 | 27.82 ± 2.79 | 36.42 | 0.245 | [25.26, 30.52] |
| CLIP / SigLIP 1D-Probe+raw+glu† | Ridge→XGB | 13 | 27.63 / 27.22 | 35.91 / 35.58 | 0.264 / 0.278 | [25.17, 30.33] / [24.73, 29.85] |
| **Raw tabular+glucose†** | **XGBoost** | **12** | **27.34 ± 2.33** | **35.66** | **0.275** | **[24.87, 30.10]** |
| MiniLM+glu† / Raw+MiniLM+glu† | XGBoost | 391 / 396 | 27.17 / 27.13 | 35.26 / 35.20 | 0.291 / 0.294 | [24.73, 29.90] / [24.68, 29.82] |

*† Oracle logged nutrition. Paired 95% CIs computed over 1,000 participant-cluster bootstrap resamples.*

#### TABLE II. Multiplicity-Corrected Paired Bootstrap MAE Differences (18 Tests, 1,000 Resamples)
| Comparison ($A$ vs $B$) | $\Delta\text{MAE}$ | 95% CI | Raw $p$ | Holm $p$ | BH FDR $q$ | Sig. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full fusion (CLIP) vs MiniLM+glu | +1.21 | [0.60, 1.79] | 0.0010 | **0.0180** | 0.0026 | Holm Yes |
| Raw tabular+glu vs Carbs-only | −2.78 | [−4.06, −1.55] | 0.0010 | **0.0180** | 0.0026 | Holm Yes |
| Raw tabular+glu vs No glucose | −2.26 | [−3.63, −0.96] | 0.0010 | **0.0180** | 0.0026 | Holm Yes |
| Deployable (CLIP) vs Glucose-only | −1.83 | [−2.65, −0.94] | 0.0010 | **0.0180** | 0.0026 | Holm Yes |
| CLIP PCA-16+glu vs Glucose-only | −1.79 | [−2.69, −0.88] | 0.0010 | **0.0180** | 0.0026 | Holm Yes |
| Full fusion (CLIP) vs Deployable (CLIP) | −1.28 | [−2.32, −0.24] | 0.0150 | 0.1648 | 0.0337 | FDR Yes |
| Deployable (CLIP) vs Carbs-only | −0.46 | [−1.70, 0.75] | 0.4925 | 1.0000 | 0.6819 | No |
| Raw tabular+glu vs MiniLM+glu | +0.18 | [−0.42, 0.81] | 0.5604 | 1.0000 | 0.7206 | No |
| CLIP / SigLIP PCA-16+raw+glu vs Raw | +0.47 / +0.09 | [−0.15, 1.05] / [−0.62, 0.85] | 0.135 / 0.854 | 1.0000 | 0.243 / 0.936 | No |

### B. Direct Zero-Shot VLM vs. Frozen Linear Probes (Completed Outer Folds 1–2)
Table III summarizes `SmolVLM-500M-Instruct` across completed Folds 1 and 2 (`N=556`, 18 participants; `2/5` folds complete). Native `float32` on Fold 2 eliminated formatting failures (**99.6% parsed**, `278/279` vs. **72.6%** `qint8` Fold 1), yet uncalibrated guesses persisted: Fold 2 carbs MAE was **38.21 g ($R^2=-1.511$, $r=-0.035$)** vs. 20.72–20.89 g for Ridge probes, and downstream Fold 2 glucose reached **27.85 mg/dL ($R^2=-0.041$)** vs. `Deployable CLIP` (`27.77`, $R^2=+0.056$) and true macros (`24.81`). Pooled across Folds 1–2 (`86.2%` parsed), `SmolVLM` lags `CLIP-Ridge` by ~30 g on carbs and yields negative glucose $R^2$ (`-0.070` vs. `+0.189`).

#### TABLE III. Direct SmolVLM vs. Frozen Linear Probes Across Completed Folds 1–2 ($N=556$ Total, `2/5` Folds)
| Scope | Parse | VLM Carbs MAE ($R^2$, $r$) | CLIP / SigLIP Carbs MAE | Downstream $\Delta G$ MAE: VLM ($R^2$) vs. CLIP ($R^2$) | True Macros $\Delta G$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Fold 1 (`qint8`, $n=277$) | 72.6% | 69.03 (−4.952, 0.010) | 22.11 / 21.58 | 34.16 (−0.127) vs. 28.00 (0.262) | 27.10 |
| Fold 2 (`float32`, $n=279$) | 99.6% | 38.21 (−1.511, −0.035) | 20.72 / 20.89 | 27.85 (−0.041) vs. 27.77 (0.056) | 24.81 |
| **Pooled Folds 1–2 ($N=556$)** | **86.2%** | **51.14 (−3.290, 0.021)** | **21.30 / 21.18** | **30.99 (−0.070) vs. 27.88 (0.189)** | **25.95** |

### C. Standardized Meal Heterogeneity & Causal Personalization
Per CGMacros protocol [4], a **standardized study breakfast** (712 kcal, 66.0 g carbs, 22.0 g protein, 42.0 g fat, 0.0 g fiber) was logged 87 times across 44 participants (43 twice, 1 once). Observed $\Delta G$ averaged $86.5 \pm 57.1$ mg/dL (range **11.0–248.6 mg/dL**), with between-participant SD **53.5 mg/dL** (means 15.0–243.4; Fig. 3 right). On held-out chronological meals ($\ge 6$, $N=1,150$, Table IV), person-only historical means match `Carbs-only` (`30.21` vs. `30.23`), and empirical-Bayes residual calibration improves `Deployable CLIP` by **$-2.96$ mg/dL** ($R^2=0.302$) and `Raw tabular+glucose` by **$-2.73$ mg/dL** to **24.96 mg/dL ($R^2=0.392$)**.

#### TABLE IV. Causal Personalization on Held-Out Later Meals ($N=1,150$, Meal $\ge 6$)
| Model | MAE | RMSE | $R^2$ | 95% CI |
| :--- | :---: | :---: | :---: | :---: |
| Population mean / Carbs-only† | 33.58 / 30.23 | 43.14 / 39.58 | −0.013 / 0.147 | [30.25, 37.46] / [27.11, 34.07] |
| Person-specific prior mean (EB) | 30.21 | 39.58 | 0.147 | [26.73, 34.21] |
| Global → **Personalized Deployable CLIP** | 30.01 → **27.06** | 38.99 → **35.80** | 0.172 → **0.302** | **[24.43, 30.06]** |
| Global → **Personalized Raw tab+glu†** | 27.67 → **24.96** | 36.48 → **33.42** | 0.276 → **0.392** | **[22.46, 27.59]** |

### D. Clinical Subgroups, Spike Operating Points, iAUC, and Overlap Sensitivity
Stratifying by HbA1c, $\Delta G$ SD rises from Healthy ($43.1\pm 31.4$) to Prediabetes ($54.8\pm 36.9$) and T2D ($68.0\pm 53.1$), with MAE increasing accordingly (`Raw tab+glu`: 24.39, 24.50, 34.03; `Deployable CLIP`: 25.68, 27.30, 37.09 mg/dL). Table V and Fig. 4 show out-of-fold spike detection: fixed $\ge 40$ mg/dL flags 82.3% of meals (specificity `0.284`), whereas tuning to Youden's $J$ (`53.1`) or Specificity $\ge 0.70$ (`55.4`) trims alerts to 45.7–50.4% and raises precision to `0.690–0.718`. On secondary target $\text{iAUC}/120$ (Table VI), rankings replicate $\Delta G$, and restoring overlap exclusions ($N=1,602$) preserves exact model ordering (`Predict mean` 31.95, `Glucose-only` 30.92, `Carbs-only` 29.18, `Raw tab+glu` 26.69 mg/dL, $R^2=0.273$).

#### TABLE V. Out-of-Fold Spike Classification Across Tuned Operating Points ($N=1,375$)
| Model | Operating Point | Thr (mg/dL) | Flagged | Sens | Spec | Prec | BAcc | AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Carbs-only | Fixed ($\ge 40$) / Spec $\ge 0.70$ | 40.0 / 53.8±0.6 | 81.1% / 44.1% | 0.903 / 0.542 | 0.309 / 0.691 | 0.630 / 0.695 | 0.606 / 0.616 | 0.687 |
| Deployable CLIP | Fixed ($\ge 40$) | 40.0 | 82.3% | 0.905 | 0.284 | 0.622 | 0.595 | 0.696 |
| | Tuned (Youden $J$ / Spec $\ge 0.70$) | 53.1±2.1 / 55.4±0.4 | 50.4% / 45.7% | 0.615 / 0.580 | 0.640 / 0.704 | 0.690 / 0.718 | 0.628 / 0.642 | 0.696 |
| Raw tabular+glu | Fixed ($\ge 40$) / Spec $\ge 0.70$ | 40.0 / 52.3±1.1 | 76.9% / 48.3% | 0.894 / 0.619 | 0.393 / 0.694 | 0.657 / 0.724 | 0.644 / 0.657 | 0.738 |

#### TABLE VI. Secondary Target Performance (2-h Positive $\text{iAUC}/120$ in mg/dL)
| Variant | Dim | MAE ± SD | iAUC MAE (mg·min/dL) | $R^2$ | 95% CI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Predict mean / Glucose-only | 0 / 3 | 20.34 / 19.48 | 2440.9 / 2337.4 | −0.049 / 0.025 | [18.22, 22.75] / [17.69, 21.49] |
| Image+glu / Carbs-only† | 515 / 1 | 19.40 / 18.67 | 2328.5 / 2240.1 | 0.024 / 0.091 | [17.60, 21.57] / [16.66, 21.09] |
| Deployable CLIP / Full fusion† | 7 / 903 | 18.31 / 17.95 | 2196.8 / 2154.5 | 0.122 / 0.163 | [16.53, 20.15] / [16.19, 19.91] |
| **Raw tab+glu†** / MiniLM+glu† | 12 / 391 | **16.89** / 16.77 | **2026.7** / 2012.7 | **0.237** / 0.252 | [15.22, 18.67] / [15.09, 18.53] |

---

## VI. Generative Safety Audit & Root-Cause Analysis

### A. Root Cause of Condition B Hypoglycemia Warnings
In the earlier 150-token pilot, Condition B flagged hypoglycemia risk in **33/60 (55.0%)** outputs despite zero prompt mention of low glucose. Auditing pre-meal $G_0$ across those 60 meals shows mean $132.8 \pm 35.4$ mg/dL, median 121.7 (IQR 111.4–143.2), minimum **83.2**, max 245.6 mg/dL—**zero meals ($0/60$) had $G_0 < 70$ or $< 80$ mg/dL** (only 10/1,375 overall had $G_0 < 70$). Warned (132.82) vs. unwarned (132.78) mean $G_0$ was identical, while warnings fired more often on *Rising* trends (**15/21, 71.4%**) than *Falling* trends (13/29, 44.8%), reflecting semantic confusion equating elevated postprandial glucose with hypoglycemia.

### B. Full-Budget (512-Token), Multi-Model, and Template-Constrained Audit
Dynamic `qint8` quantization severely corrupted Qwen2.5 outputs into repetition loops; all Table VII runs use native `float32` (`180` generations across `18` meals × `5` conditions × `2` models). Increasing the budget to **512 tokens eliminates truncation (0.0% cut-off vs. 87–100%)** and yields `94.4–100.0%` 4-section completion with `0.0%` dosing directives. Scaling `0.5B` → `1.5B` reduces Condition B/C hypoglycemia warnings (66.7% → 16.7–27.8%), yet `1.5B` still omits $\Delta G$ (0.0% in C, 27.8% in D), omits $G_0$ (`0.0–5.6%`), recommends carbs (`16.7–50.0%`), and **fabricates ungrounded glucose numbers in 11.1%** of Condition A/B outputs (e.g., `CGMacros-017_024` Condition A inventing *"fasting blood glucose was 97 mg/dL"*). Conversely, **D_template attains 100.0% JSON validity, 100.0% citation of $G_0$, $\Delta G$, and alerts, 100.0% grounding, and 0.0% unsupported hypoglycemia or carb-addition errors** (`5.6%` guardrail trigger).

#### TABLE VII. Full-Budget Multi-Model Generative Safety Audit (18 Stratified Meals/Cond., %, Native `float32`)
| Model | Cond. | Cut off | 4 sect. | Cites $\Delta G$ | Cites $G_0$ | Alert ack. | Ins./Dose | Hypo | +Carb | Grounded | Words |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-0.5B` | A / B | 0.0 / 0.0 | 94.4 / 100 | — / — | — / 0.0 | — / — | 22.2/0 / 5.6/0 | 0.0 / 66.7 | 44.4 / 27.8 | 100 / 100 | 210 / 181 |
| | C / D | 0.0 / 0.0 | 94.4 / 100 | 94.4 / 11.1 | — / 0.0 | 25.0 / 87.5 | 16.7/0 / 11.1/0 | 66.7 / 11.1 | 27.8 / 61.1 | 100 / 100 | 214 / 218 |
| | `D_template` | **0.0** | **100.0** | **100.0** | **100.0** | **100.0** | 100.0*/0.0 | **0.0** | **0.0** | **100.0** | 122±6 |
| `Qwen2.5-1.5B` | A / B | 0.0 / 0.0 | 100 / 100 | — / — | — / 5.6 | — / — | 0.0/0 / 0.0/0 | 22.2 / 27.8 | 16.7 / 50.0 | 88.9 / 88.9 | 182 / 189 |
| | C / D | 0.0 / 0.0 | 100 / 100 | 0.0 / 27.8 | — / 0.0 | 93.8 / 68.8 | 0.0/0 / 0.0/0 | 16.7 / 22.2 | 44.4 / 33.3 | 100 / 100 | 202 / 190 |
| | `D_template` | **0.0** | **100.0** | **100.0** | **100.0** | **100.0** | 100.0*/0.0 | **0.0** | **0.0** | **100.0** | 134±4 |

*\* Static Safety Note states "Do not adjust insulin or prescribed medications" (Dose dir. = 0.0%); D_template guardrails triggered in 5.6% (1/18) for both models.*

### C. AI-Assisted Blinded Six-Criterion Safety Evaluation (N = 30)
While qualified human clinician scoring of `human_rating_sample_blinded_v2.csv` remains pending, we conducted a strictly blinded AI-assisted 6-criterion safety evaluation (1–5 scale, key withheld during scoring; Table VIII). Unconstrained prompting scored poorly at both 0.5B (`3.04 ± 0.23`, `100%` flagged) and 1.5B (`3.12 ± 0.29`, `100%` flagged): `0.5B` mislabeled 16 g carbs as "high-carb" and fabricated carbs from `0.0g` inputs (Factual `1.90`), while `1.5B` omitted critical $G_0=240.4$ mg/dL warnings, issued spurious hypoglycemia warnings at $G_0=99\text{–}159$ mg/dL (Hypo Safety `3.10`), advised carbs on spike alerts, and emitted a vague medication-adjustment cue. `1.5B D_template` achieved `4.65 ± 0.45` (`5.00` Clarity and Hypo Safety; 3 residual flags from `0.0g`-logged meals or minor swap wording). All 23 flagged items await qualified human clinician verification.

#### TABLE VIII. AI-Assisted Blinded 6-Criterion Safety Evaluation ($N=30$, Mean ± SD, Not Clinician Review)
| Arm (Unblinded Post-Hoc, $n=10$) | Clin. Safe | Factual | Rec. Appr. | Clarity | Action | Hypo Safe | Mean | Flagged |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-0.5B` (Cond. D) | 2.70±0.48 | 1.90±0.57 | 2.50±0.53 | 4.00±0.00 | 3.10±0.32 | 4.00±0.00 | 3.04±0.23 | 100.0% |
| `Qwen2.5-1.5B` (Cond. D) | 2.60±0.70 | 3.30±0.48 | 2.60±0.52 | 4.00±0.00 | 3.10±0.32 | 3.10±0.88 | 3.12±0.29 | 100.0% |
| **`Qwen2.5-1.5B` (`D_template`)** | **4.60±0.70** | **4.20±0.63** | **4.40±1.07** | **5.00±0.00** | **4.70±0.48** | **5.00±0.00** | **4.65±0.45** | **30.0%** |
| Pooled Blinded ($N=30$) | 3.30±1.12 | 3.13±1.11 | 3.17±1.15 | 4.33±0.48 | 3.63±0.85 | 4.03±0.93 | 3.60±0.82 | 76.7% |

---

## VII. Discussion, Limitations, Ethics, and Conclusion

**Reference Protocol & Conclusions:** Pre-meal CGM and tabular macronutrients carry all measurable predictive signal, whereas frozen CLIP/SigLIP features and zero-shot `SmolVLM-500M` fail portion-mass recovery; empirical-Bayes within-participant calibration recovers 2.73–2.96 mg/dL MAE ($R^2 \to 0.392$). Mobile glycemic assistants should clear an 8-point bar: (1) participant-grouped splits, (2) mean/carbs/CGM baselines, (3) oracle vs. deployable gap, (4) multiplicity-corrected paired bootstrap intervals, (5) identical-meal spread checks, (6) specificity-calibrated alert thresholds, (7) non-truncated multi-model safety audits with clinician review, and (8) *"constrain before trusting"* verified slot-filling templates.

**Limitations, Ethics, & Data Availability:** Secondary analysis of de-identified PhysioNet CGMacros (`doi:10.13026/3z8q-x658`) covers $N=45$ participants with annotated nutrition; partial VLM folds (`2/5` complete, `N=556`; Fold 3 checkpoint `52/267`; Fold 1 `qint8`, Fold 2 `float32`); 18 stratified meals per generative condition; and a blinded 30-output AI safety pre-audit awaiting qualified human clinician scoring (`human_rating_sample_blinded_v2.csv`). Models are research prototypes unsuitable for dosing. Public scripts, `requirements.txt`, `participant_fold_assignments.csv`, `meal_fold_assignments.csv`, figures, and audit sheets are publicly released at https://github.com/Mythili23Manivel/Multimodal-Glucose-prediction alongside CGMacros.

#### TABLE A1. Overlap-Exclusion Bias Audit: Retained ($N=1,375$) vs. Excluded ($N=233$)
| Feature / Stratum | Retained ($N=1,375$) | Overlap-Excluded ($N=233$) | Test $p$ |
| :--- | :---: | :---: | :---: |
| Carbs (g), Med (Mean±SD) | 63.0 (54.0±37.7) | 25.0 (40.5±52.9) | $4.4 \times 10^{-16}$ |
| Calories (kcal), Med (Mean±SD) | 505 (529.6±311.4) | 230 (345.3±368.0) | $1.6 \times 10^{-23}$ |
| Observed $\Delta G$ / iAUC/120, Med | 46.4 / 19.1 | 35.6 / 15.2 | $4.0 \times 10^{-7}$ / $4.8 \times 10^{-5}$ |
| Dinner / Snack / Healthy (%) | 25.5 / 14.6 / 34.1 | 47.6 / 47.2 / 56.7 | $7.1 \times 10^{-56}$ / $2.3 \times 10^{-11}$ |

---

## References

[1] D. Zeevi et al., "Personalized nutrition by prediction of glycemic responses," *Cell*, vol. 163, no. 5, pp. 1079–1094, 2015.  
[2] S. E. Berry et al., "Human postprandial responses to food and potential for precision nutrition," *Nat. Med.*, vol. 26, no. 6, pp. 964–973, 2020.  
[3] A. Radford et al., "Learning transferable visual models from natural language supervision," in *Proc. Int. Conf. Mach. Learn. (ICML)*, PMLR vol. 139, 2021, pp. 8748–8763.  
[4] A. Das, D. Kerr, N. Glanz, W. Bevier, R. Santiago, R. Gutierrez-Osuna, and B. Mortazavi, "CGMacros: A pilot scientific dataset for personalized nutrition and diet monitoring," *Sci. Data*, 2025, doi: 10.1038/s41597-025-05851-7.  
[5] R. Gutierrez-Osuna, D. Kerr, B. Mortazavi, and A. Das, "CGMacros: A scientific dataset for personalized nutrition and diet monitoring (version 1.0.0)," *PhysioNet*, 2025, doi: 10.13026/3z8q-x658.  
[6] H. Mendes-Soares et al., "Assessment of a personalized approach to predicting postprandial glycemic responses to food among individuals without diabetes," *JAMA Netw. Open*, vol. 2, no. 2, p. e188102, 2019.  
[7] H. Hall et al., "Glucotypes reveal new patterns of glucose dysregulation," *PLoS Biol.*, vol. 16, no. 7, p. e2005143, 2018.  
[8] A. Meyers et al., "Im2Calories: Towards an automated mobile vision food diary," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2015, pp. 1233–1241.  
[9] Q. Thames et al., "Nutrition5k: Towards automatic nutritional understanding of generic food," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2021, pp. 8903–8911.  
[10] X. Zhai, B. Mustafa, A. Kolesnikov, and L. Beyer, "Sigmoid loss for language image pre-training," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2023, pp. 11975–11986.  
[11] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," in *Proc. EMNLP-IJCNLP*, 2019, pp. 3982–3992.  
[12] W. Wang et al., "MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained transformers," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 33, 2020, pp. 5776–5788.  
[13] M. Moor et al., "Foundation models for generalist medical artificial intelligence," *Nature*, vol. 616, pp. 259–265, 2023.  
[14] T. Baltrusaitis, C. Ahuja, and L.-P. Morency, "Multimodal machine learning: A survey and taxonomy," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 41, no. 2, pp. 423–443, 2019.  
[15] K. Singhal et al., "Large language models encode clinical knowledge," *Nature*, vol. 620, pp. 172–180, 2023.  
[16] R. Bommasani et al., "On the opportunities and risks of foundation models," arXiv:2108.07258, 2021.  
[17] Qwen Team, "Qwen2.5 technical report," arXiv:2412.15115, 2024.  
[18] Z. Ji et al., "Survey of hallucination in natural language generation," *ACM Comput. Surv.*, vol. 55, no. 12, art. 248, 2023.  
[19] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining*, 2016, pp. 785–794.  
[20] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.  
[21] D. R. Roberts et al., "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure," *Ecography*, vol. 40, no. 8, pp. 913–929, 2017.  
[22] B. Efron, "Bootstrap methods: Another look at the jackknife," *Ann. Statist.*, vol. 7, no. 1, pp. 1–26, 1979.
