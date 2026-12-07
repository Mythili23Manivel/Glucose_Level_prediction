"""
run_extension_experiments.py - GlucoCopilot extension experiments:
A) Raw tabular baselines (Ridge & XGBoost with/without glucose, plus MiniLM)
B) Second frozen image encoder (SigLIP Base patch16-224)
C) Clinical subgroup analysis by participant health group (Healthy, Prediabetes, T2D)
D) Paired participant-cluster bootstrap differences (1,000 resamples, seed 42)
E) Export CSVs and detailed markdown summary
"""

import os
import time
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sentence_transformers import SentenceTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(y_true, y_pred):
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return mae, rmse, r2


def tune_ridge_inner(X_tr, y_tr, groups_tr, alphas=[0.1, 1.0, 10.0, 100.0, 500.0, 1000.0, 2000.0, 5000.0]):
    inner_gkf = GroupKFold(n_splits=4)
    best_alpha = alphas[0]
    best_val_mae = float('inf')
    for a in alphas:
        fold_maes = []
        for in_tr, in_val in inner_gkf.split(X_tr, y_tr, groups=groups_tr):
            scaler = StandardScaler()
            X_in_tr = scaler.fit_transform(X_tr[in_tr])
            X_in_val = scaler.transform(X_tr[in_val])
            clf = Ridge(alpha=a, random_state=42)
            clf.fit(X_in_tr, y_tr[in_tr])
            fold_maes.append(mean_absolute_error(y_tr[in_val], clf.predict(X_in_val)))
        avg_mae = np.mean(fold_maes)
        if avg_mae < best_val_mae:
            best_val_mae = avg_mae
            best_alpha = a
    return best_alpha


def tune_xgboost_inner(X_tr, y_tr, groups_tr, depths=[2, 3, 4, 6]):
    inner_gkf = GroupKFold(n_splits=4)
    best_depth = depths[0]
    best_val_mae = float('inf')
    for d in depths:
        fold_maes = []
        for in_tr, in_val in inner_gkf.split(X_tr, y_tr, groups=groups_tr):
            scaler = StandardScaler()
            X_in_tr = scaler.fit_transform(X_tr[in_tr])
            X_in_val = scaler.transform(X_tr[in_val])
            model = xgb.XGBRegressor(max_depth=d, n_estimators=100, learning_rate=0.05, random_state=42, n_jobs=-1)
            model.fit(X_in_tr, y_tr[in_tr])
            fold_maes.append(mean_absolute_error(y_tr[in_val], model.predict(X_in_val)))
        avg_mae = np.mean(fold_maes)
        if avg_mae < best_val_mae:
            best_val_mae = avg_mae
            best_depth = d
    return best_depth


def compute_participant_bootstrap_ci(y_true, y_pred, groups, n_boot=1000, seed=42):
    unique_p = np.unique(groups)
    n_p = len(unique_p)
    rng = np.random.RandomState(seed)
    boot_maes = []
    p_to_idx = {p: np.where(groups == p)[0] for p in unique_p}
    for _ in range(n_boot):
        sample_p = rng.choice(unique_p, size=n_p, replace=True)
        idx_list = [p_to_idx[p] for p in sample_p]
        boot_idx = np.concatenate(idx_list)
        mae = np.mean(np.abs(y_true[boot_idx] - y_pred[boot_idx]))
        boot_maes.append(mae)
    ci_low, ci_high = np.percentile(boot_maes, [2.5, 97.5])
    return float(ci_low), float(ci_high)


def run_group_kfold_eval(X, y, groups, model_type, n_splits=5):
    gkf = GroupKFold(n_splits=n_splits)
    oof_preds = np.zeros(len(y), dtype=np.float32)
    fold_maes, fold_rmses, fold_r2s = [], [], []
    for tr, te in gkf.split(X, y, groups=groups):
        X_tr, y_tr, g_tr = X[tr], y[tr], groups[tr]
        X_te, y_te = X[te], y[te]
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        if model_type == "mean":
            pred_te = np.full_like(y_te, fill_value=y_tr.mean())
        elif model_type == "ridge":
            alpha = tune_ridge_inner(X_tr, y_tr, g_tr)
            clf = Ridge(alpha=alpha, random_state=42)
            clf.fit(X_tr_s, y_tr)
            pred_te = clf.predict(X_te_s)
        elif model_type == "xgboost":
            depth = tune_xgboost_inner(X_tr, y_tr, g_tr)
            model = xgb.XGBRegressor(max_depth=depth, n_estimators=100, learning_rate=0.05, random_state=42, n_jobs=-1)
            model.fit(X_tr_s, y_tr)
            pred_te = model.predict(X_te_s)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")
        oof_preds[te] = pred_te
        m, r, r2 = compute_metrics(y_te, pred_te)
        fold_maes.append(m)
        fold_rmses.append(r)
        fold_r2s.append(r2)
    return {
        "mae_mean": float(np.mean(fold_maes)),
        "mae_std": float(np.std(fold_maes)),
        "rmse_mean": float(np.mean(fold_rmses)),
        "rmse_std": float(np.std(fold_rmses)),
        "r2_mean": float(np.mean(fold_r2s)),
        "r2_std": float(np.std(fold_r2s)),
        "fold_maes": [float(x) for x in fold_maes],
        "oof_preds": oof_preds
    }


def main():
    t_start = time.time()
    plot_data_dir = r"e:\international\plot_data"
    os.makedirs(plot_data_dir, exist_ok=True)
    
    print("=" * 70)
    print("GlucoCopilot: Extension Experiments Pipeline")
    print("=" * 70)
    
    # 1. LOAD DATASET (Exact 1,375 clean meals)
    meals_csv = r"e:\international\data\meals_clean.csv"
    df = pd.read_csv(meals_csv)
    df = df[df['fiber'] <= 100].copy().reset_index(drop=True)
    n_meals = len(df)
    n_participants = df['participant_id'].nunique()
    print(f"Loaded {n_meals} clean meals across {n_participants} participants.")
    
    # Normalize meal_type
    def clean_mtype(mt):
        s = str(mt).lower().strip()
        if s in ["snacks", "snack 1"]:
            return "snack"
        return s
    df['meal_type'] = df['meal_type'].apply(clean_mtype)
    
    # 2. CLINICAL HEALTH GROUP MAPPING FROM bio.csv
    bio_path = r"e:\international\CGMacros_dateshifted365\CGMacros\bio.csv"
    bio_df = pd.read_csv(bio_path)
    bio_df['participant_id'] = bio_df['subject'].apply(lambda x: f"CGMacros-{x:03d}")
    
    def classify_health_group(a1c):
        if a1c < 5.7:
            return "Healthy"
        elif a1c <= 6.4:
            return "Prediabetes"
        else:
            return "T2D"
            
    bio_df['health_group'] = bio_df['A1c PDL (Lab)'].apply(classify_health_group)
    df = pd.merge(df, bio_df[['participant_id', 'health_group', 'A1c PDL (Lab)']], on='participant_id', how='left')
    
    print("\nClinical Subgroup Counts:")
    for hg, sub_df in df.groupby('health_group'):
        print(f"  - {hg}: {len(sub_df)} meals, {sub_df['participant_id'].nunique()} participants")
        
    # 3. EXTRACT / LOAD TEXT AND IMAGE FEATURES
    minilm_cache = r"e:\international\data\features_minilm_v2.npz"
    if os.path.exists(minilm_cache):
        print(f"\nLoading cached MiniLM embeddings from {minilm_cache}...")
        v2_text_embeds = np.load(minilm_cache)['text_embeds'].astype(np.float32)
    else:
        print("\nEncoding meal descriptions with Sentence-Transformers all-MiniLM-L6-v2...")
        rebuilt_texts = []
        for _, r in df.iterrows():
            rebuilt_texts.append(
                f"{r['meal_type']}: {r['calories']:.0f} calories, {r['carbs']:.1f}g carbs, "
                f"{r['protein']:.1f}g protein, {r['fat']:.1f}g fat, {r['fiber']:.1f}g fiber."
            )
        text_model = SentenceTransformer('all-MiniLM-L6-v2')
        v2_text_embeds = text_model.encode(rebuilt_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        v2_text_embeds = np.asarray(v2_text_embeds, dtype=np.float32)
        np.savez_compressed(minilm_cache, text_embeds=v2_text_embeds)
        print(f"Saved MiniLM embeddings to {minilm_cache} (shape: {v2_text_embeds.shape})")

    # Load SigLIP embeddings
    siglip_cache = r"e:\international\data\features_siglip.npz"
    siglip_npz = np.load(siglip_cache, allow_pickle=True)
    v2_siglip_embeds = siglip_npz['siglip_embeds'].astype(np.float32)
    print(f"Loaded SigLIP embeddings from {siglip_cache} (shape: {v2_siglip_embeds.shape})")
    
    # Basic numeric features
    v2_y = df['glucose_rise'].values.astype(np.float32)
    v2_groups = df['participant_id'].values.astype(str)
    v2_macros = df[['carbs', 'protein', 'fat', 'fiber']].values.astype(np.float32)
    v2_glucose = df[['mean_glucose', 'last_glucose', 'glucose_slope']].values.astype(np.float32)
    v2_calories = df['calories'].values.reshape(-1, 1).astype(np.float32)
    
    # Meal type one-hot: sorted ['breakfast', 'dinner', 'lunch', 'snack']
    mtype_dummies = pd.get_dummies(df['meal_type'])[['breakfast', 'dinner', 'lunch', 'snack']].values.astype(np.float32)
    
    # Raw tabular feature sets:
    # 5 numeric macros/calories + 4 meal_type one-hot = 9 dims
    raw_tabular_9d = np.hstack([v2_macros, v2_calories, mtype_dummies])
    raw_tabular_12d = np.hstack([raw_tabular_9d, v2_glucose])
    raw_tabular_minilm_glu_396d = np.hstack([raw_tabular_9d, v2_text_embeds, v2_glucose])
    
    # SigLIP feature sets
    siglip_glu_771d = np.hstack([v2_siglip_embeds, v2_glucose])
    # Full fusion: SigLIP (768) + Text (384) + Macros (4) + Glucose (3) = 1159 dims
    siglip_full_fusion_1159d = np.hstack([v2_siglip_embeds, v2_text_embeds, v2_macros, v2_glucose])
    
    # 4. LOAD EXISTING V2 OOF PREDICTIONS & BASELINES
    old_oof_path = r"e:\international\plot_data\oof_predictions.csv"
    df_old_oof = pd.read_csv(old_oof_path)
    
    all_oof_preds = {}
    for col in df_old_oof.columns:
        if col.startswith("pred_"):
            variant_name = col.replace("pred_", "")
            all_oof_preds[variant_name] = df_old_oof[col].values.astype(np.float32)

    # 5. EXECUTE EXPERIMENT A & B EVALUATIONS
    extension_models = [
        # A) Raw Tabular Baselines
        ("Raw tabular + glucose (Ridge)", raw_tabular_12d, "ridge", "Ridge", 12),
        ("Raw tabular + glucose (XGB)", raw_tabular_12d, "xgboost", "XGBoost", 12),
        ("Raw tabular (no glucose, Ridge)", raw_tabular_9d, "ridge", "Ridge", 9),
        ("Raw tabular (no glucose, XGB)", raw_tabular_9d, "xgboost", "XGBoost", 9),
        ("Raw tabular + MiniLM + glucose (Ridge)", raw_tabular_minilm_glu_396d, "ridge", "Ridge", 396),
        ("Raw tabular + MiniLM + glucose (XGB)", raw_tabular_minilm_glu_396d, "xgboost", "XGBoost", 396),
        
        # B) Second Frozen Image Encoder (SigLIP Base)
        ("SigLIP-only (Ridge)", v2_siglip_embeds, "ridge", "Ridge", 768),
        ("SigLIP-only (XGB)", v2_siglip_embeds, "xgboost", "XGBoost", 768),
        ("SigLIP+glucose (Ridge)", siglip_glu_771d, "ridge", "Ridge", 771),
        ("SigLIP+glucose (XGB)", siglip_glu_771d, "xgboost", "XGBoost", 771),
        ("Full fusion (SigLIP, Ridge)", siglip_full_fusion_1159d, "ridge", "Ridge", 1159),
        ("Full fusion (SigLIP, XGB)", siglip_full_fusion_1159d, "xgboost", "XGBoost", 1159),
    ]
    
    cv_records = []
    print("\nRunning Cross-Validation for New Variants...")
    for name, X_feat, mtype, fam, dim in extension_models:
        t0_mod = time.time()
        print(f"  --> Evaluating {name} ({fam}, {dim} dims)...")
        res = run_group_kfold_eval(X_feat, v2_y, v2_groups, model_type=mtype, n_splits=5)
        all_oof_preds[name] = res["oof_preds"]
        ci_low, ci_high = compute_participant_bootstrap_ci(v2_y, res["oof_preds"], v2_groups, n_boot=1000)
        
        rec = {
            "Variant": name,
            "Model": fam,
            "Dim": dim,
            "MAE": res["mae_mean"],
            "MAE Std": res["mae_std"],
            "RMSE": res["rmse_mean"],
            "RMSE Std": res["rmse_std"],
            "R2": res["r2_mean"],
            "R2 Std": res["r2_std"],
            "Pooled MAE": float(mean_absolute_error(v2_y, res["oof_preds"])),
            "CI Low": ci_low,
            "CI High": ci_high,
            "Time (s)": round(time.time() - t0_mod, 1)
        }
        cv_records.append(rec)
        print(f"      Result: MAE = {res['mae_mean']:.2f} ± {res['mae_std']:.2f}, R² = {res['r2_mean']:.4f}, CI = [{ci_low:.2f}, {ci_high:.2f}] ({rec['Time (s)']}s)")

    # 6. SIGLIP DEPLOYABLE PIPELINE (image -> Ridge -> 4 macros -> XGBoost stacker with glucose)
    print("\n  --> Evaluating Deployable Pipeline (SigLIP -> Ridge -> 4 macros -> XGBoost stacker with glucose)...")
    t0_st = time.time()
    gkf = GroupKFold(n_splits=5)
    siglip_stacked_oof_preds = np.zeros(n_meals, dtype=np.float32)
    siglip_fold_maes, siglip_fold_rmses, siglip_fold_r2s = [], [], []
    siglip_oof_estimated_macros = np.zeros_like(v2_macros)
    
    for tr, te in gkf.split(v2_siglip_embeds, v2_y, groups=v2_groups):
        img_tr, img_te = v2_siglip_embeds[tr], v2_siglip_embeds[te]
        mac_tr, mac_te = v2_macros[tr], v2_macros[te]
        glu_tr, glu_te = v2_glucose[tr], v2_glucose[te]
        y_tr, y_te = v2_y[tr], v2_y[te]
        g_tr = v2_groups[tr]
        
        # Inner 4-fold GroupKFold for stacker training
        inner_gkf = GroupKFold(n_splits=4)
        inner_oof_macros = np.zeros_like(mac_tr)
        for in_tr, in_val in inner_gkf.split(img_tr, mac_tr, groups=g_tr):
            scaler_inner = StandardScaler()
            X_in_tr_s = scaler_inner.fit_transform(img_tr[in_tr])
            X_in_val_s = scaler_inner.transform(img_tr[in_val])
            ridge_inner = Ridge(alpha=1000.0, random_state=42).fit(X_in_tr_s, mac_tr[in_tr])
            inner_oof_macros[in_val] = ridge_inner.predict(X_in_val_s)
            
        X_stack_tr = np.hstack([inner_oof_macros, glu_tr])
        scaler_stack = StandardScaler()
        X_stack_tr_s = scaler_stack.fit_transform(X_stack_tr)
        
        depth = tune_xgboost_inner(X_stack_tr, y_tr, g_tr)
        xgb_stack = xgb.XGBRegressor(max_depth=depth, n_estimators=100, learning_rate=0.05, random_state=42, n_jobs=-1)
        xgb_stack.fit(X_stack_tr_s, y_tr)
        
        # Test time: Ridge fit on whole training fold
        scaler_outer = StandardScaler()
        X_img_tr_s = scaler_outer.fit_transform(img_tr)
        X_img_te_s = scaler_outer.transform(img_te)
        ridge_outer = Ridge(alpha=1000.0, random_state=42).fit(X_img_tr_s, mac_tr)
        mac_te_pred = ridge_outer.predict(X_img_te_s)
        siglip_oof_estimated_macros[te] = mac_te_pred
        
        X_stack_te = np.hstack([mac_te_pred, glu_te])
        X_stack_te_s = scaler_stack.transform(X_stack_te)
        pred_te = xgb_stack.predict(X_stack_te_s)
        siglip_stacked_oof_preds[te] = pred_te
        
        m, r, r2 = compute_metrics(y_te, pred_te)
        siglip_fold_maes.append(m)
        siglip_fold_rmses.append(r)
        siglip_fold_r2s.append(r2)

    name_siglip_stack = "Deployable pipeline (SigLIP)"
    all_oof_preds[name_siglip_stack] = siglip_stacked_oof_preds
    ci_low_sst, ci_high_sst = compute_participant_bootstrap_ci(v2_y, siglip_stacked_oof_preds, v2_groups, n_boot=1000)
    
    rec_sst = {
        "Variant": name_siglip_stack,
        "Model": "Stacked Ridge->XGB",
        "Dim": 7,
        "MAE": float(np.mean(siglip_fold_maes)),
        "MAE Std": float(np.std(siglip_fold_maes)),
        "RMSE": float(np.mean(siglip_fold_rmses)),
        "RMSE Std": float(np.std(siglip_fold_rmses)),
        "R2": float(np.mean(siglip_fold_r2s)),
        "R2 Std": float(np.std(siglip_fold_r2s)),
        "Pooled MAE": float(mean_absolute_error(v2_y, siglip_stacked_oof_preds)),
        "CI Low": ci_low_sst,
        "CI High": ci_high_sst,
        "Time (s)": round(time.time() - t0_st, 1)
    }
    cv_records.append(rec_sst)
    print(f"      Result: MAE = {rec_sst['MAE']:.2f} ± {rec_sst['MAE Std']:.2f}, R² = {rec_sst['R2']:.4f}, CI = [{ci_low_sst:.2f}, {ci_high_sst:.2f}] ({rec_sst['Time (s)']}s)")
    
    df_new_cv = pd.DataFrame(cv_records)
    df_new_cv.to_csv(os.path.join(plot_data_dir, "extension_cv_results.csv"), index=False)

    # 7. SIGLIP NUTRIENT ESTIMATION ACCURACY (OUT-OF-FOLD)
    print("\nNutrient Estimation Accuracy from SigLIP:")
    nutrients = ["Carbs", "Protein", "Fat", "Fiber"]
    siglip_nut_rows = []
    for i, nut_name in enumerate(nutrients):
        true_nut = v2_macros[:, i]
        pred_nut = siglip_oof_estimated_macros[:, i]
        r2_nut = float(r2_score(true_nut, pred_nut))
        mae_nut = float(mean_absolute_error(true_nut, pred_nut))
        rmse_nut = float(np.sqrt(mean_squared_error(true_nut, pred_nut)))
        pr, _ = pearsonr(true_nut, pred_nut)
        siglip_nut_rows.append({
            "Nutrient": nut_name,
            "R2": round(r2_nut, 4),
            "MAE (g)": round(mae_nut, 2),
            "RMSE (g)": round(rmse_nut, 2),
            "Pearson r": round(float(pr), 4),
            "Reference Mean (g)": round(float(np.mean(true_nut)), 2),
            "Reference Std (g)": round(float(np.std(true_nut)), 2)
        })
        print(f"  - {nut_name}: R² = {r2_nut:.4f}, MAE = {mae_nut:.2f}g, Pearson r = {pr:.4f}")
    df_siglip_nutrients = pd.DataFrame(siglip_nut_rows)
    df_siglip_nutrients.to_csv(os.path.join(plot_data_dir, "extension_nutrient_estimation_siglip.csv"), index=False)

    # 8. EXPERIMENT C: SUBGROUP ANALYSIS BY PARTICIPANT HEALTH GROUP
    print("\nExperiment C: Health Group Subgroup Analysis...")
    subgroup_models = [
        ("Nutrition+glucose (MiniLM)", "Text+macros+glucose (no image)"),
        ("Deployable pipeline (CLIP)", "Image-estimated macros + glucose (fixed)"),
        ("Deployable pipeline (SigLIP)", "Deployable pipeline (SigLIP)"),
        ("Raw tabular + glucose (XGB)", "Raw tabular + glucose (XGB)")
    ]
    
    subgroup_rows = []
    for hg in ["Healthy", "Prediabetes", "T2D"]:
        hg_mask = (df['health_group'] == hg).values
        n_meals_hg = int(hg_mask.sum())
        n_p_hg = int(df.loc[hg_mask, 'participant_id'].nunique())
        mean_rise_hg = float(np.mean(v2_y[hg_mask]))
        std_rise_hg = float(np.std(v2_y[hg_mask]))
        
        for disp_name, pred_key in subgroup_models:
            pred_vals = all_oof_preds[pred_key][hg_mask]
            true_vals = v2_y[hg_mask]
            m_hg, r_hg, r2_hg = compute_metrics(true_vals, pred_vals)
            subgroup_rows.append({
                "Health Group": hg,
                "Participants": n_p_hg,
                "Meals": n_meals_hg,
                "Group Mean Rise": round(mean_rise_hg, 2),
                "Group Std Rise": round(std_rise_hg, 2),
                "Model Variant": disp_name,
                "MAE (mg/dL)": round(m_hg, 2),
                "RMSE (mg/dL)": round(r_hg, 2),
                "R2": round(r2_hg, 4)
            })
            print(f"  [{hg}] {disp_name}: MAE = {m_hg:.2f}, R² = {r2_hg:.4f}")
            
    df_subgroups = pd.DataFrame(subgroup_rows)
    df_subgroups.to_csv(os.path.join(plot_data_dir, "extension_subgroup_health.csv"), index=False)

    # 9. PAIRED PARTICIPANT-CLUSTER BOOTSTRAP COMPARISONS
    print("\nRunning Paired Participant-Cluster Bootstrap Differences (1,000 resamples)...")
    unique_p = np.unique(v2_groups)
    n_p = len(unique_p)
    rng = np.random.RandomState(42)
    p_to_idx = {p: np.where(v2_groups == p)[0] for p in unique_p}
    
    paired_comparisons = [
        # Requested 1: raw tabular+glucose vs nutrition+glucose (MiniLM)
        ("Raw tabular + glucose (XGB)", "Text+macros+glucose (no image)",
         "Raw tabular+glucose (XGB) vs Nutrition+glucose (MiniLM)"),
        
        # Requested 2: new encoder vs CLIP for image+glucose
        ("SigLIP+glucose (XGB)", "Image+glucose (XGB)",
         "SigLIP+glucose (XGB) vs CLIP+glucose (XGB)"),
        ("SigLIP+glucose (Ridge)", "Image+glucose (Ridge)",
         "SigLIP+glucose (Ridge) vs CLIP+glucose (Ridge)"),
         
        # Requested 3: new encoder vs CLIP for full fusion
        ("Full fusion (SigLIP, XGB)", "Full fusion (XGB)",
         "Full fusion (SigLIP, XGB) vs Full fusion (CLIP, XGB)"),
        ("Full fusion (SigLIP, Ridge)", "Full fusion (Ridge)",
         "Full fusion (SigLIP, Ridge) vs Full fusion (CLIP, Ridge)"),
         
        # Requested 4: deployable(new encoder) vs deployable(CLIP)
        ("Deployable pipeline (SigLIP)", "Image-estimated macros + glucose (fixed)",
         "Deployable pipeline (SigLIP) vs Deployable pipeline (CLIP)")
    ]
    
    paired_rows = []
    for model_a, model_b, label in paired_comparisons:
        pred_a = all_oof_preds[model_a]
        pred_b = all_oof_preds[model_b]
        diffs = []
        a_better_count = 0
        for _ in range(1000):
            sample_p = rng.choice(unique_p, size=n_p, replace=True)
            boot_idx = np.concatenate([p_to_idx[p] for p in sample_p])
            mae_a = np.mean(np.abs(v2_y[boot_idx] - pred_a[boot_idx]))
            mae_b = np.mean(np.abs(v2_y[boot_idx] - pred_b[boot_idx]))
            diff = mae_a - mae_b
            diffs.append(diff)
            if mae_a < mae_b:
                a_better_count += 1
        diff_mean = float(np.mean(diffs))
        ci_l, ci_h = np.percentile(diffs, [2.5, 97.5])
        prop_better = round(a_better_count / 1000.0, 4)
        paired_rows.append({
            "Comparison": label,
            "Model A": model_a,
            "Model B": model_b,
            "Mean MAE Difference (A - B)": round(diff_mean, 2),
            "95% CI (Difference)": f"[{ci_l:.2f}, {ci_h:.2f}]",
            "CI Lower": round(float(ci_l), 2),
            "CI Upper": round(float(ci_h), 2),
            "Proportion A Better": prop_better
        })
        print(f"  {label}: Diff = {diff_mean:+.2f} mg/dL, 95% CI = [{ci_l:.2f}, {ci_h:.2f}], Prop A Better = {prop_better:.4f}")
        
    df_paired = pd.DataFrame(paired_rows)
    df_paired.to_csv(os.path.join(plot_data_dir, "extension_paired_differences.csv"), index=False)

    # 10. SAVE UPDATED OOF PREDICTIONS & CONSOLIDATED CV TABLE
    # Update oof dataframe
    for col_name, preds in all_oof_preds.items():
        save_col = f"pred_{col_name}" if not col_name.startswith("pred_") else col_name
        df_old_oof[save_col] = preds
    df_old_oof.to_csv(os.path.join(plot_data_dir, "extension_oof_predictions.csv"), index=False)
    
    # Load old cv results to produce consolidated table
    old_cv_path = r"e:\international\plot_data\cv_results.csv"
    df_old_cv = pd.read_csv(old_cv_path)
    # Add Pooled MAE to old cv
    pooled_maes_old = []
    for _, r in df_old_cv.iterrows():
        var_name = r['Variant']
        if var_name in all_oof_preds:
            pooled_maes_old.append(float(mean_absolute_error(v2_y, all_oof_preds[var_name])))
        else:
            pooled_maes_old.append(np.nan)
    df_old_cv['Pooled MAE'] = pooled_maes_old
    
    df_consolidated = pd.concat([df_old_cv, df_new_cv], ignore_index=True)
    df_consolidated.to_csv(os.path.join(plot_data_dir, "all_cv_results_consolidated.csv"), index=False)
    
    # 11. GENERATE MARKDOWN SUMMARY
    md_path = r"e:\international\extension_results.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# GlucoCopilot Extension Experiments: Results Summary\n\n")
        f.write("All experiments evaluate on the exact 1,375 cleaned meals across 45 participants using 5-fold outer GroupKFold, 4-fold inner GroupKFold tuning, seed 42, and 1,000 participant cluster bootstrap resamples.\n\n")
        
        f.write("## 1. Cross-Validation Performance (Mean ± SD across folds, Pooled Out-of-Fold MAE & 95% Bootstrap CI)\n\n")
        f.write("| Variant | Model Family | Dim | MAE (mg/dL) | RMSE (mg/dL) | R² | Pooled MAE (mg/dL) | 95% Bootstrap CI |\n")
        f.write("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for _, r in df_consolidated.iterrows():
            f.write(f"| {r['Variant']} | {r['Model']} | {int(r['Dim'])} | {r['MAE']:.2f} ± {r['MAE Std']:.2f} | {r['RMSE']:.2f} ± {r['RMSE Std']:.2f} | {r['R2']:.4f} ± {r['R2 Std']:.4f} | {r['Pooled MAE']:.2f} | [{r['CI Low']:.2f}, {r['CI High']:.2f}] |\n")
            
        f.write("\n## 2. Paired Bootstrap Differences (1,000 Participant-Cluster Resamples)\n\n")
        f.write("| Comparison (Model A vs Model B) | Mean Difference (A − B, mg/dL) | 95% CI (Difference) | Proportion A Better |\n")
        f.write("| :--- | :---: | :---: | :---: |\n")
        for _, r in df_paired.iterrows():
            f.write(f"| {r['Comparison']} | {r['Mean MAE Difference (A - B)']:+.2f} | {r['95% CI (Difference)']} | {r['Proportion A Better']:.4f} |\n")
            
        f.write("\n## 3. Subgroup Analysis by Clinical Health Group (HbA1c Status)\n\n")
        f.write("| Health Group | HbA1c Criterion | Participants | Meals | Model Variant | MAE (mg/dL) | RMSE (mg/dL) | R² |\n")
        f.write("| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |\n")
        for _, r in df_subgroups.iterrows():
            crit = "< 5.7%" if r['Health Group'] == "Healthy" else ("5.7% – 6.4%" if r['Health Group'] == "Prediabetes" else "> 6.4%")
            f.write(f"| {r['Health Group']} | {crit} | {r['Participants']} | {r['Meals']} | {r['Model Variant']} | {r['MAE (mg/dL)']:.2f} | {r['RMSE (mg/dL)']:.2f} | {r['R2']:.4f} |\n")
            
        f.write("\n## 4. Nutrient Estimation Accuracy from SigLIP vs CLIP (Out-of-Fold)\n\n")
        f.write("| Nutrient | SigLIP R² | SigLIP MAE (g) | SigLIP Pearson r | CLIP R² (v2) | CLIP MAE (g) | CLIP Pearson r (v2) |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        clip_ref = {
            "Carbs": {"r2": 0.1579, "mae": 21.37, "r": 0.4046},
            "Protein": {"r2": 0.2518, "mae": 17.96, "r": 0.5025},
            "Fat": {"r2": 0.1062, "mae": 12.59, "r": 0.3336},
            "Fiber": {"r2": 0.2095, "mae": 3.50, "r": 0.4645}
        }
        for _, r in df_siglip_nutrients.iterrows():
            nut = r['Nutrient']
            c = clip_ref[nut]
            f.write(f"| {nut} | {r['R2']:.4f} | {r['MAE (g)']:.2f} | {r['Pearson r']:.4f} | {c['r2']:.4f} | {c['mae']:.2f} | {c['r']:.4f} |\n")
            
        f.write("\n\n*Pipeline execution completed in " + f"{time.time() - t_start:.1f} seconds.*\n")

    print(f"\nAll outputs saved successfully! Markdown summary written to {md_path}")
    print(f"Total time elapsed: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
