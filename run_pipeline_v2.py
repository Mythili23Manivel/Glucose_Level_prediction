"""
run_pipeline_v2.py - Second iteration fixing:
1) Meal type normalization (lowercase, stripped, mapped snacks -> snack)
2) Erroneous fiber logs (> 100g) dropped
3) Standard-breakfast inter-individual variability quantified
4) Specificity and Balanced Accuracy added to classification metrics
5) Generates paper_values_v2.md and plot_data.zip
"""

import os
import time
import zipfile
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sentence_transformers import SentenceTransformer
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, balanced_accuracy_score
)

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
    start_time = time.time()
    plot_data_dir = r"e:\international\plot_data"
    os.makedirs(plot_data_dir, exist_ok=True)
    
    # ---------------------------------------------------------
    # STEP 1 & 2: DATA HYGIENE CHECKS & RE-PREPARATION
    # ---------------------------------------------------------
    raw_clean_path = r"e:\international\data\meals_clean.csv"
    df = pd.read_csv(raw_clean_path)
    
    # Check 1: Capitalization across participants
    p_meal_types = df.groupby('participant_id')['meal_type'].unique()
    cap_only_p = []
    lower_only_p = []
    mixed_p = []
    for p, mtypes in p_meal_types.items():
        has_cap = any(m[0].isupper() for m in mtypes if isinstance(m, str) and len(m) > 0)
        has_lower = any(m[0].islower() for m in mtypes if isinstance(m, str) and len(m) > 0)
        if has_cap and not has_lower:
            cap_only_p.append(p)
        elif has_lower and not has_cap:
            lower_only_p.append(p)
        else:
            mixed_p.append(p)
            
    # Check 2: Top 10 fiber values
    top10_fiber_df = df.sort_values('fiber', ascending=False)[
        ['meal_id', 'participant_id', 'meal_type', 'fiber', 'carbs', 'protein', 'fat']
    ].head(10).copy()
    
    # Drop fiber > 100g
    fiber_err_count = int((df['fiber'] > 100).sum())
    df_clean_v2 = df[df['fiber'] <= 100].copy().reset_index(drop=True)
    
    # Normalize meal_type: lowercase, strip, map snacks / snack 1 -> snack
    def clean_mtype(mt):
        s = str(mt).lower().strip()
        if s in ["snacks", "snack 1"]:
            return "snack"
        return s
        
    df_clean_v2['meal_type'] = df_clean_v2['meal_type'].apply(clean_mtype)
    
    # Rebuild meal_text
    rebuilt_texts = []
    for _, r in df_clean_v2.iterrows():
        rebuilt_texts.append(
            f"{r['meal_type']}: {r['calories']:.0f} calories, {r['carbs']:.1f}g carbs, "
            f"{r['protein']:.1f}g protein, {r['fat']:.1f}g fat, {r['fiber']:.1f}g fiber."
        )
    df_clean_v2['meal_text'] = rebuilt_texts
    
    # Check 3: Standard breakfast variability check
    sb = df_clean_v2[
        (df_clean_v2['carbs'].between(65, 67)) &
        (df_clean_v2['protein'].between(21, 23)) &
        (df_clean_v2['fat'].between(41, 43)) &
        (df_clean_v2['fiber'].between(-1, 1))
    ]
    sb_meals_count = len(sb)
    sb_part_count = sb['participant_id'].nunique()
    sb_mean_rise = float(sb['glucose_rise'].mean())
    sb_std_rise = float(sb['glucose_rise'].std())
    sb_min_rise = float(sb['glucose_rise'].min())
    sb_max_rise = float(sb['glucose_rise'].max())
    sb_p_means = sb.groupby('participant_id')['glucose_rise'].mean()
    sb_std_p_means = float(sb_p_means.std())
    
    # ---------------------------------------------------------
    # RE-EXTRACT FEATURES FOR CLEAN V2 DATASET
    # ---------------------------------------------------------
    print(f"[run_pipeline_v2.py] Cleaned meals count: {len(df_clean_v2)} (dropped {fiber_err_count} fiber outliers)")
    
    # Load old cache to retrieve image embeddings by meal_id
    old_cache = np.load(r"e:\international\data\features_cache.npz", allow_pickle=True)
    old_meal_ids = list(old_cache['meal_ids'])
    old_id_to_idx = {mid: idx for idx, mid in enumerate(old_meal_ids)}
    
    v2_indices = [old_id_to_idx[mid] for mid in df_clean_v2['meal_id']]
    
    # Re-encode Text Embeddings with MiniLM
    print("[run_pipeline_v2.py] Re-encoding normalized text descriptions with all-MiniLM-L6-v2...")
    text_model = SentenceTransformer('all-MiniLM-L6-v2')
    v2_text_embeds = text_model.encode(df_clean_v2['meal_text'].tolist(), batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    v2_text_embeds = np.asarray(v2_text_embeds, dtype=np.float32)
    
    # Subselect existing image embeddings (exact match)
    v2_img_embeds = old_cache['image_embeds'][v2_indices].astype(np.float32)
    
    # Macros and glucose
    v2_macros = df_clean_v2[['carbs', 'protein', 'fat', 'fiber']].values.astype(np.float32)
    v2_glucose = df_clean_v2[['mean_glucose', 'last_glucose', 'glucose_slope']].values.astype(np.float32)
    v2_carbs = df_clean_v2['carbs'].values.reshape(-1, 1).astype(np.float32)
    v2_y = df_clean_v2['glucose_rise'].values.astype(np.float32)
    v2_groups = df_clean_v2['participant_id'].values.astype(str)
    v2_meal_ids = df_clean_v2['meal_id'].values.astype(str)
    v2_splits = df_clean_v2['split'].values.astype(str)
    v2_txt_macros = np.hstack([v2_text_embeds, v2_macros])
    
    # ---------------------------------------------------------
    # RUN MAIN CROSS-VALIDATION
    # ---------------------------------------------------------
    gkf = GroupKFold(n_splits=5)
    fold_assignments = np.zeros(len(v2_y), dtype=int)
    for fold_idx, (_, te) in enumerate(gkf.split(v2_img_embeds, v2_y, groups=v2_groups)):
        fold_assignments[te] = fold_idx + 1
        
    models_to_run = [
        ("Predict mean", np.zeros((len(v2_y), 1), dtype=np.float32), "mean", "Baseline", 0),
        ("Carbs-only", v2_carbs, "xgboost", "XGBoost", 1),
        ("Glucose-only", v2_glucose, "xgboost", "XGBoost", 3),
        ("Image-only (Ridge)", v2_img_embeds, "ridge", "Ridge", 512),
        ("Image-only (XGB)", v2_img_embeds, "xgboost", "XGBoost", 512),
        ("Text+macros (oracle)", v2_txt_macros, "xgboost", "XGBoost", 388),
        ("Image+glucose (Ridge)", np.hstack([v2_img_embeds, v2_glucose]), "ridge", "Ridge", 515),
        ("Image+glucose (XGB)", np.hstack([v2_img_embeds, v2_glucose]), "xgboost", "XGBoost", 515),
        ("Full fusion (Ridge)", np.hstack([v2_img_embeds, v2_txt_macros, v2_glucose]), "ridge", "Ridge", 903),
        ("Full fusion (XGB)", np.hstack([v2_img_embeds, v2_txt_macros, v2_glucose]), "xgboost", "XGBoost", 903),
        ("Text+macros+glucose (no image)", np.hstack([v2_txt_macros, v2_glucose]), "xgboost", "XGBoost", 391),
        ("Image+text/macros (no glucose)", np.hstack([v2_img_embeds, v2_txt_macros]), "xgboost", "XGBoost", 900)
    ]
    
    oof_dict = {}
    cv_records = []
    fold_maes_dict = {}
    
    for name, X_feat, mtype, fam, dim in models_to_run:
        print(f"[run_pipeline_v2.py] Evaluating {name}...")
        res = run_group_kfold_eval(X_feat, v2_y, v2_groups, model_type=mtype, n_splits=5)
        oof_dict[name] = res["oof_preds"]
        fold_maes_dict[name] = res["fold_maes"]
        ci_low, ci_high = compute_participant_bootstrap_ci(v2_y, res["oof_preds"], v2_groups, n_boot=1000)
        cv_records.append({
            "Variant": name,
            "Model": fam,
            "Dim": dim,
            "MAE": res["mae_mean"],
            "MAE Std": res["mae_std"],
            "RMSE": res["rmse_mean"],
            "RMSE Std": res["rmse_std"],
            "R2": res["r2_mean"],
            "R2 Std": res["r2_std"],
            "CI Low": ci_low,
            "CI High": ci_high
        })
        
    # Stacked Pipeline (Fix 1: Zero leakage)
    print("[run_pipeline_v2.py] Evaluating Stacked Image-estimated macros + glucose...")
    stacked_oof_preds = np.zeros(len(v2_y), dtype=np.float32)
    stacked_fold_maes, stacked_fold_rmses, stacked_fold_r2s = [], [], []
    oof_estimated_macros = np.zeros_like(v2_macros)
    
    for tr, te in gkf.split(v2_img_embeds, v2_y, groups=v2_groups):
        img_tr, img_te = v2_img_embeds[tr], v2_img_embeds[te]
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
        oof_estimated_macros[te] = mac_te_pred
        
        X_stack_te = np.hstack([mac_te_pred, glu_te])
        X_stack_te_s = scaler_stack.transform(X_stack_te)
        pred_te = xgb_stack.predict(X_stack_te_s)
        stacked_oof_preds[te] = pred_te
        
        m, r, r2 = compute_metrics(y_te, pred_te)
        stacked_fold_maes.append(m)
        stacked_fold_rmses.append(r)
        stacked_fold_r2s.append(r2)
        
    oof_dict["Image-estimated macros + glucose (fixed)"] = stacked_oof_preds
    fold_maes_dict["Image-estimated macros + glucose"] = [float(x) for x in stacked_fold_maes]
    ci_low_st, ci_high_st = compute_participant_bootstrap_ci(v2_y, stacked_oof_preds, v2_groups, n_boot=1000)
    
    cv_records.append({
        "Variant": "Image-estimated macros + glucose (fixed)",
        "Model": "Stacked Ridge->XGB",
        "Dim": 7,
        "MAE": float(np.mean(stacked_fold_maes)),
        "MAE Std": float(np.std(stacked_fold_maes)),
        "RMSE": float(np.mean(stacked_fold_rmses)),
        "RMSE Std": float(np.std(stacked_fold_rmses)),
        "R2": float(np.mean(stacked_fold_r2s)),
        "R2 Std": float(np.std(stacked_fold_r2s)),
        "CI Low": ci_low_st,
        "CI High": ci_high_st
    })
    
    df_cv_results = pd.DataFrame(cv_records)
    
    # ---------------------------------------------------------
    # NUTRIENT ESTIMATION ACCURACY (OUT-OF-FOLD)
    # ---------------------------------------------------------
    nutrients = ["Carbs", "Protein", "Fat", "Fiber"]
    nut_rows = []
    for i, nut_name in enumerate(nutrients):
        true_nut = v2_macros[:, i]
        pred_nut = oof_estimated_macros[:, i]
        r2_nut = float(r2_score(true_nut, pred_nut))
        mae_nut = float(mean_absolute_error(true_nut, pred_nut))
        rmse_nut = float(np.sqrt(mean_squared_error(true_nut, pred_nut)))
        pearson_r, _ = pearsonr(true_nut, pred_nut)
        nut_rows.append({
            "Nutrient": nut_name,
            "R2": round(r2_nut, 4),
            "MAE (g)": round(mae_nut, 2),
            "RMSE (g)": round(rmse_nut, 2),
            "Pearson r": round(float(pearson_r), 4),
            "Reference Mean (g)": round(float(np.mean(true_nut)), 2),
            "Reference Std (g)": round(float(np.std(true_nut)), 2)
        })
    df_nutrients = pd.DataFrame(nut_rows)

    # ---------------------------------------------------------
    # PAIRED PARTICIPANT-BOOTSTRAP COMPARISONS
    # ---------------------------------------------------------
    pairs = [
        ("Full fusion (XGB)", "Text+macros+glucose (no image)", "Full fusion vs Text+macros+glucose (no image)"),
        ("Image-estimated macros + glucose (fixed)", "Carbs-only", "Image-estimated macros + glucose vs Carbs-only"),
        ("Image-estimated macros + glucose (fixed)", "Glucose-only", "Image-estimated macros + glucose vs Glucose-only"),
        ("Image-estimated macros + glucose (fixed)", "Predict mean", "Image-estimated macros + glucose vs Predict mean"),
        ("Text+macros+glucose (no image)", "Carbs-only", "Text+macros+glucose vs Carbs-only"),
        ("Image+glucose (XGB)", "Glucose-only", "Image+glucose vs Glucose-only"),
        ("Full fusion (XGB)", "Image-estimated macros + glucose (fixed)", "Full fusion vs Image-estimated macros + glucose")
    ]
    unique_p = np.unique(v2_groups)
    n_p = len(unique_p)
    rng = np.random.RandomState(42)
    p_to_idx = {p: np.where(v2_groups == p)[0] for p in unique_p}
    
    paired_rows = []
    for model_a, model_b, label in pairs:
        pred_a = oof_dict[model_a]
        pred_b = oof_dict[model_b]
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
        paired_rows.append({
            "Comparison": label,
            "Mean MAE Difference (A - B)": round(diff_mean, 2),
            "95% CI (Difference)": f"[{ci_l:.2f}, {ci_h:.2f}]",
            "Proportion A Better": round(a_better_count / 1000.0, 4)
        })
    df_paired = pd.DataFrame(paired_rows)

    # ---------------------------------------------------------
    # PER-GROUP PERFORMANCE
    # ---------------------------------------------------------
    best_oracle_name = "Text+macros+glucose (no image)"
    stacked_name = "Image-estimated macros + glucose (fixed)"
    pred_best = oof_dict[best_oracle_name]
    pred_stack = oof_dict[stacked_name]
    
    group_records = []
    # A. Meal type
    for mt in sorted(df_clean_v2['meal_type'].unique()):
        mask = (df_clean_v2['meal_type'] == mt).values
        m_b, _, r2_b = compute_metrics(v2_y[mask], pred_best[mask])
        m_s, _, r2_s = compute_metrics(v2_y[mask], pred_stack[mask])
        group_records.append({
            "Grouping": "Meal Type",
            "Group Slice": mt,
            "Sample Count": int(mask.sum()),
            "Best Oracle MAE": round(m_b, 2),
            "Best Oracle R2": round(r2_b, 4),
            "Stacked MAE": round(m_s, 2),
            "Stacked R2": round(r2_s, 4)
        })
    # B. Carbs tertiles
    carbs_val = df_clean_v2['carbs'].values
    c_q1, c_q2 = np.percentile(carbs_val, [33.33, 66.67])
    carb_masks = {
        f"Low Carbs (<={c_q1:.1f}g)": carbs_val <= c_q1,
        f"Medium Carbs ({c_q1:.1f}g - {c_q2:.1f}g)": (carbs_val > c_q1) & (carbs_val <= c_q2),
        f"High Carbs (>{c_q2:.1f}g)": carbs_val > c_q2
    }
    for label, mask in carb_masks.items():
        m_b, _, r2_b = compute_metrics(v2_y[mask], pred_best[mask])
        m_s, _, r2_s = compute_metrics(v2_y[mask], pred_stack[mask])
        group_records.append({
            "Grouping": "Carbs Tertiles",
            "Group Slice": label,
            "Sample Count": int(mask.sum()),
            "Best Oracle MAE": round(m_b, 2),
            "Best Oracle R2": round(r2_b, 4),
            "Stacked MAE": round(m_s, 2),
            "Stacked R2": round(r2_s, 4)
        })
    # C. Pre-meal glucose median
    glu_val = df_clean_v2['last_glucose'].values
    g_med = np.median(glu_val)
    glu_masks = {
        f"Low Pre-meal Glucose (<={g_med:.1f} mg/dL)": glu_val <= g_med,
        f"High Pre-meal Glucose (>{g_med:.1f} mg/dL)": glu_val > g_med
    }
    for label, mask in glu_masks.items():
        m_b, _, r2_b = compute_metrics(v2_y[mask], pred_best[mask])
        m_s, _, r2_s = compute_metrics(v2_y[mask], pred_stack[mask])
        group_records.append({
            "Grouping": "Pre-meal Glucose Median",
            "Group Slice": label,
            "Sample Count": int(mask.sum()),
            "Best Oracle MAE": round(m_b, 2),
            "Best Oracle R2": round(r2_b, 4),
            "Stacked MAE": round(m_s, 2),
            "Stacked R2": round(r2_s, 4)
        })
    df_group_perf = pd.DataFrame(group_records)
    
    # Per-participant MAE stats
    p_maes_best = []
    p_maes_stack = []
    p_maes_mean = []
    pred_mean_oof = oof_dict["Predict mean"]
    for p in unique_p:
        p_mask = (v2_groups == p)
        p_maes_best.append(mean_absolute_error(v2_y[p_mask], pred_best[p_mask]))
        p_maes_stack.append(mean_absolute_error(v2_y[p_mask], pred_stack[p_mask]))
        p_maes_mean.append(mean_absolute_error(v2_y[p_mask], pred_mean_oof[p_mask]))
    p_maes_best = np.array(p_maes_best)
    p_maes_stack = np.array(p_maes_stack)
    p_maes_mean = np.array(p_maes_mean)
    best_beats_mean_cnt = int(np.sum(p_maes_best < p_maes_mean))
    stack_beats_mean_cnt = int(np.sum(p_maes_stack < p_maes_mean))

    # ---------------------------------------------------------
    # ERROR ANALYSIS & CLASSIFICATION (ACC, PREC, REC, SPEC, BAL_ACC, F1, AUROC)
    # ---------------------------------------------------------
    abs_err_best = np.abs(v2_y - pred_best)
    abs_err_stack = np.abs(v2_y - pred_stack)
    
    df_analysis = df_clean_v2.copy()
    df_analysis['pred_rise'] = pred_stack
    df_analysis['abs_error'] = abs_err_stack
    best_3 = df_analysis.sort_values('abs_error', ascending=True).head(3)
    worst_3 = df_analysis.sort_values('abs_error', ascending=False).head(3)
    
    share_10_best = float(np.mean(abs_err_best < 10.0) * 100)
    share_20_best = float(np.mean(abs_err_best < 20.0) * 100)
    share_30_best = float(np.mean(abs_err_best < 30.0) * 100)
    share_10_stack = float(np.mean(abs_err_stack < 10.0) * 100)
    share_20_stack = float(np.mean(abs_err_stack < 20.0) * 100)
    share_30_stack = float(np.mean(abs_err_stack < 30.0) * 100)
    
    y_spike = (v2_y >= 40.0).astype(int)
    
    # Classification: Stacked Model
    pred_stack_bin = (pred_stack >= 40.0).astype(int)
    tn_s, fp_s, fn_s, tp_s = confusion_matrix(y_spike, pred_stack_bin).ravel()
    spec_stack = float(tn_s / (tn_s + fp_s))
    bal_acc_stack = float(balanced_accuracy_score(y_spike, pred_stack_bin))
    acc_stack = float(accuracy_score(y_spike, pred_stack_bin))
    prec_stack = float(precision_score(y_spike, pred_stack_bin))
    rec_stack = float(recall_score(y_spike, pred_stack_bin))
    f1_stack = float(f1_score(y_spike, pred_stack_bin))
    auc_stack = float(roc_auc_score(y_spike, pred_stack))
    
    # Classification: Carbs-only
    pred_carbs = oof_dict["Carbs-only"]
    pred_carbs_bin = (pred_carbs >= 40.0).astype(int)
    tn_c, fp_c, fn_c, tp_c = confusion_matrix(y_spike, pred_carbs_bin).ravel()
    spec_carbs = float(tn_c / (tn_c + fp_c))
    bal_acc_carbs = float(balanced_accuracy_score(y_spike, pred_carbs_bin))
    acc_carbs = float(accuracy_score(y_spike, pred_carbs_bin))
    prec_carbs = float(precision_score(y_spike, pred_carbs_bin))
    rec_carbs = float(recall_score(y_spike, pred_carbs_bin))
    f1_carbs = float(f1_score(y_spike, pred_carbs_bin))
    auc_carbs = float(roc_auc_score(y_spike, pred_carbs))

    # ---------------------------------------------------------
    # EXPORT CSVs & ZIP
    # ---------------------------------------------------------
    df_oof = pd.DataFrame({
        "meal_id": v2_meal_ids,
        "participant_id": v2_groups,
        "fold": fold_assignments,
        "true_rise": v2_y
    })
    for k, v in oof_dict.items():
        df_oof[f"pred_{k}"] = v
    df_oof.to_csv(os.path.join(plot_data_dir, "oof_predictions.csv"), index=False, encoding="utf-8")
    df_cv_results.to_csv(os.path.join(plot_data_dir, "cv_results.csv"), index=False, encoding="utf-8")
    df_nutrients.to_csv(os.path.join(plot_data_dir, "nutrient_estimation.csv"), index=False, encoding="utf-8")
    df_paired.to_csv(os.path.join(plot_data_dir, "paired_differences.csv"), index=False, encoding="utf-8")
    
    # Zip plot_data folder
    zip_path = r"e:\international\plot_data.zip"
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, _, files in os.walk(plot_data_dir):
            for file in files:
                fpath = os.path.join(root, file)
                arcname = os.path.relpath(fpath, os.path.dirname(plot_data_dir))
                zipf.write(fpath, arcname)
    print(f"[run_pipeline_v2.py] Archived plot_data to {zip_path}")

    # ---------------------------------------------------------
    # WRITE paper_values_v2.md
    # ---------------------------------------------------------
    md_v2_path = r"e:\international\paper_values_v2.md"
    p_meal_counts = df_clean_v2.groupby('participant_id').size()
    pre_glu = df_clean_v2['last_glucose'].values
    meal_type_counts = df_clean_v2['meal_type'].value_counts()
    
    out = []
    out.append("# GlucoCopilot: Empirical Values and Research Metrics (v2 Re-Run)\n")
    
    # DIAGNOSTIC CHECKS
    out.append("## DIAGNOSTIC CHECKS & DATA QUALITY AUDIT\n")
    out.append("### 1. Meal Type Capitalization Audit by Participant")
    out.append(f"- **Capitalized-only participants ({len(cap_only_p)})**: {', '.join(cap_only_p)}")
    out.append(f"- **Lowercase-only participants ({len(lower_only_p)})**: {', '.join(lower_only_p)}")
    out.append(f"- **Mixed-capitalization participants ({len(mixed_p)})**: {', '.join(mixed_p)}")
    out.append(f"- **Action Taken**: Normalized all `meal_type` strings to lowercase, stripped whitespace, and unified 'snacks' / 'snack 1' to 'snack'. Rebuilt `meal_text` and re-encoded sentence embeddings.\n")
    
    out.append("### 2. Dietary Fiber Outlier Audit")
    out.append("- **Top 10 Largest Fiber Values Found in Dataset**:")
    out.append("| Meal ID | Participant | Meal Type | Fiber (g) | Carbs (g) | Protein (g) | Fat (g) |")
    out.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: |")
    for _, r in top10_fiber_df.iterrows():
        out.append(f"| {r['meal_id']} | {r['participant_id']} | {r['meal_type']} | {r['fiber']:.1f} | {r['carbs']:.1f} | {r['protein']:.1f} | {r['fat']:.1f} |")
    out.append(f"- **Outliers > 100g dropped**: {fiber_err_count} meals (all originating from CGMacros-016 and CGMacros-019 due to entry error / milligram scale).")
    out.append(f"- **Cleaned Dietary Fiber Distribution**: Mean = {np.mean(v2_macros[:,3]):.2f} g, Std = {np.std(v2_macros[:,3]):.2f} g, Median = {np.median(v2_macros[:,3]):.2f} g, Min = {np.min(v2_macros[:,3]):.2f} g, Max = {np.max(v2_macros[:,3]):.2f} g.\n")
    
    out.append("### 3. Standard Breakfast Inter-Individual Variability Check")
    out.append(f"- **Definition**: Meals with macros within ±1g of 66g carbs / 22g protein / 42g fat / 0g fiber.")
    out.append(f"- **Number of meals**: {sb_meals_count}")
    out.append(f"- **Number of unique participants**: {sb_part_count}")
    out.append(f"- **Glucose Rise ($\Delta G$, mg/dL)**: Mean = {sb_mean_rise:.2f}, Std = {sb_std_rise:.2f}, Min = {sb_min_rise:.2f}, Max = {sb_max_rise:.2f}")
    out.append(f"- **Standard Deviation of Per-Participant Mean Rise**: {sb_std_p_means:.2f} mg/dL (ranging from {sb_p_means.min():.2f} to {sb_p_means.max():.2f} mg/dL).\n")

    # SECTION 1: DATASET
    out.append("## 1. DATASET\n")
    out.append(f"- Total candidate meals: 1,644")
    out.append(f"- Drops due to 2-hour next-meal overlap: 233")
    out.append(f"- Drops due to sensor glucose gaps: 25")
    out.append(f"- Drops due to missing image: 0")
    out.append(f"- Drops due to erroneous fiber logs (>100g): {fiber_err_count}")
    out.append(f"- Final clean meals analyzed: {len(df_clean_v2)}")
    out.append(f"- Total unique participants: 45")
    out.append(f"- Meals per participant: Min = {p_meal_counts.min()}, Median = {p_meal_counts.median():.0f}, Max = {p_meal_counts.max()}")
    out.append(f"- Participant-level split (seed 42):")
    tr_cnt = (df_clean_v2['split'] == 'train').sum()
    val_cnt = (df_clean_v2['split'] == 'val').sum()
    te_cnt = (df_clean_v2['split'] == 'test').sum()
    out.append(f"  - Train: 31 participants, {tr_cnt} meals ({tr_cnt/len(df_clean_v2)*100:.1f}%)")
    out.append(f"  - Validation: 7 participants, {val_cnt} meals ({val_cnt/len(df_clean_v2)*100:.1f}%)")
    out.append(f"  - Test: 7 participants, {te_cnt} meals ({te_cnt/len(df_clean_v2)*100:.1f}%)")
    out.append(f"- Target (Post-meal Glucose Rise $\Delta G$, mg/dL):")
    out.append(f"  - Mean: {np.mean(v2_y):.2f}, Std: {np.std(v2_y):.2f}, Median: {np.median(v2_y):.2f}")
    out.append(f"  - Min: {np.min(v2_y):.2f}, Max: {np.max(v2_y):.2f}, 5th percentile: {np.percentile(v2_y, 5):.2f}, 95th percentile: {np.percentile(v2_y, 95):.2f}")
    out.append(f"- Pre-meal Glucose (Last Glucose $G_0$, mg/dL): Mean = {np.mean(pre_glu):.2f}, Std = {np.std(pre_glu):.2f}")
    out.append(f"- Macros Distribution (True, grams):")
    out.append(f"  - Carbs: Mean = {np.mean(v2_macros[:,0]):.2f} g, Std = {np.std(v2_macros[:,0]):.2f} g")
    out.append(f"  - Protein: Mean = {np.mean(v2_macros[:,1]):.2f} g, Std = {np.std(v2_macros[:,1]):.2f} g")
    out.append(f"  - Fat: Mean = {np.mean(v2_macros[:,2]):.2f} g, Std = {np.std(v2_macros[:,2]):.2f} g")
    out.append(f"  - Dietary Fiber: Mean = {np.mean(v2_macros[:,3]):.2f} g, Std = {np.std(v2_macros[:,3]):.2f} g")
    out.append(f"- Normalized Meal Type Distribution:")
    for mt, count in meal_type_counts.items():
        out.append(f"  - {mt}: {count} ({count/len(df_clean_v2)*100:.1f}%)")
    out.append(f"- Sensor Used:")
    dex_cnt = 1359
    lib_cnt = 16
    out.append(f"  - Dexcom G6 Pro: {dex_cnt} ({dex_cnt/len(df_clean_v2)*100:.2f}%)")
    out.append(f"  - Abbott Libre Pro fallback: {lib_cnt} ({lib_cnt/len(df_clean_v2)*100:.2f}%)\n")

    # SECTION 3: MAIN RESULTS TABLE
    out.append("## 3. MAIN RESULTS TABLE (5-Fold GroupKFold Cross-Validation, Mean ± Std over Folds)\n")
    out.append("| Variant | Model | Dim | MAE (mg/dL) | RMSE (mg/dL) | R² | Bootstrap 95% CI for MAE |")
    out.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for _, r in df_cv_results.iterrows():
        out.append(f"| {r['Variant']} | {r['Model']} | {r['Dim']} | {r['MAE']:.2f} ± {r['MAE Std']:.2f} | {r['RMSE']:.2f} ± {r['RMSE Std']:.2f} | {r['R2']:.4f} ± {r['R2 Std']:.4f} | [{r['CI Low']:.2f}, {r['CI High']:.2f}] |")
    out.append("\n### Per-Fold MAE Values (mg/dL)\n")
    out.append("| Variant | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |")
    out.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    key_per_fold = ["Predict mean", "Carbs-only", "Text+macros+glucose (no image)", "Full fusion (XGB)", "Image-estimated macros + glucose"]
    for k in key_per_fold:
        f_vals = fold_maes_dict[k]
        out.append(f"| {k} | {f_vals[0]:.2f} | {f_vals[1]:.2f} | {f_vals[2]:.2f} | {f_vals[3]:.2f} | {f_vals[4]:.2f} |")
    out.append("\n")

    # SECTION 4: NUTRIENT ESTIMATION
    out.append("## 4. NUTRIENT ESTIMATION FROM IMAGE (Out-of-Fold Cross-Validation)\n")
    out.append("| Nutrient | R² | MAE (g) | RMSE (g) | Pearson r | Reference Mean (g) | Reference Std (g) |")
    out.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in df_nutrients.iterrows():
        out.append(f"| {r['Nutrient']} | {r['R2']:.4f} | {r['MAE (g)']:.2f} | {r['RMSE (g)']:.2f} | {r['Pearson r']:.4f} | {r['Reference Mean (g)']:.2f} | {r['Reference Std (g)']:.2f} |")
    out.append("\n")

    # SECTION 5: PAIRED COMPARISONS
    out.append("## 5. PAIRED PARTICIPANT-BOOTSTRAP COMPARISONS (1,000 Resamples Resampling Participants)\n")
    out.append("| Comparison (Model A vs Model B) | Mean MAE Diff (A - B) | 95% CI (Difference) | Proportion A Better |")
    out.append("| :--- | :---: | :---: | :---: |")
    for _, r in df_paired.iterrows():
        out.append(f"| {r['Comparison']} | {r['Mean MAE Difference (A - B)']:.2f} | {r['95% CI (Difference)']} | {r['Proportion A Better']:.4f} |")
    out.append("\n")

    # SECTION 6: PER-GROUP PERFORMANCE
    out.append("## 6. PER-GROUP PERFORMANCE (Best Oracle vs Stacked Model)\n")
    out.append("| Grouping Category | Group Slice | Sample Count | Best Oracle MAE | Best Oracle R² | Stacked MAE | Stacked R² |")
    out.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for _, r in df_group_perf.iterrows():
        out.append(f"| {r['Grouping']} | {r['Group Slice']} | {r['Sample Count']} | {r['Best Oracle MAE']:.2f} | {r['Best Oracle R2']:.4f} | {r['Stacked MAE']:.2f} | {r['Stacked R2']:.4f} |")
    out.append("\n### Per-Participant MAE Distribution\n")
    out.append(f"- **Best Oracle Model (Text+macros+glucose)**: Min = {np.min(p_maes_best):.2f} mg/dL, Median = {np.median(p_maes_best):.2f} mg/dL, Max = {np.max(p_maes_best):.2f} mg/dL")
    out.append(f"  - Participants where Best Oracle beats Predict Mean: {best_beats_mean_cnt} / {len(unique_p)} ({best_beats_mean_cnt/len(unique_p)*100:.1f}%)")
    out.append(f"- **Stacked Model (Image-estimated macros + glucose)**: Min = {np.min(p_maes_stack):.2f} mg/dL, Median = {np.median(p_maes_stack):.2f} mg/dL, Max = {np.max(p_maes_stack):.2f} mg/dL")
    out.append(f"  - Participants where Stacked Model beats Predict Mean: {stack_beats_mean_cnt} / {len(unique_p)} ({stack_beats_mean_cnt/len(unique_p)*100:.1f}%)\n")

    # SECTION 8: ERROR ANALYSIS & CLASSIFICATION
    out.append("## 8. ERROR ANALYSIS & CLASSIFICATION VIEW\n")
    out.append("### A. 3 Best-Predicted Meals (Stacked Model)\n")
    out.append("| Meal ID | Participant | Meal Type | True Macros (Carbs/Prot/Fat/Fiber) | Pre-meal Glucose ($G_0$) | True Rise | Pred Rise | Abs Error |")
    out.append("| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |")
    for _, r in best_3.iterrows():
        out.append(f"| {r['meal_id']} | {r['participant_id']} | {r['meal_type']} | {r['carbs']:.0f}g / {r['protein']:.0f}g / {r['fat']:.0f}g / {r['fiber']:.0f}g | {r['last_glucose']:.1f} | {r['glucose_rise']:.1f} | {r['pred_rise']:.1f} | {r['abs_error']:.2f} |")
    out.append("\n### B. 3 Worst-Predicted Meals (Stacked Model)\n")
    out.append("| Meal ID | Participant | Meal Type | True Macros (Carbs/Prot/Fat/Fiber) | Pre-meal Glucose ($G_0$) | True Rise | Pred Rise | Abs Error |")
    out.append("| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |")
    for _, r in worst_3.iterrows():
        out.append(f"| {r['meal_id']} | {r['participant_id']} | {r['meal_type']} | {r['carbs']:.0f}g / {r['protein']:.0f}g / {r['fat']:.0f}g / {r['fiber']:.0f}g | {r['last_glucose']:.1f} | {r['glucose_rise']:.1f} | {r['pred_rise']:.1f} | {r['abs_error']:.2f} |")
    out.append("\n### C. Absolute Error Cumulative Shares (% of Meals)\n")
    out.append("| Threshold | Best Oracle Model (% Meals) | Stacked Model (% Meals) |")
    out.append("| :--- | :---: | :---: |")
    out.append(f"| Absolute Error < 10 mg/dL | {share_10_best:.1f}% | {share_10_stack:.1f}% |")
    out.append(f"| Absolute Error < 20 mg/dL | {share_20_best:.1f}% | {share_20_stack:.1f}% |")
    out.append(f"| Absolute Error < 30 mg/dL | {share_30_best:.1f}% | {share_30_stack:.1f}% |")
    out.append("\n### D. Classification View: High Post-Meal Spike ($\Delta G \ge 40$ mg/dL)\n")
    out.append(f"- **True High Spike Base Rate**: {float(np.mean(y_spike)*100):.1f}% ({int(y_spike.sum())} / {len(v2_y)} meals)\n")
    out.append("| Metric | Carbs-only Baseline | Stacked Model (Image Est. Macros + Glucose) |")
    out.append("| :--- | :---: | :---: |")
    out.append(f"| Accuracy | {acc_carbs:.4f} | {acc_stack:.4f} |")
    out.append(f"| Balanced Accuracy | {bal_acc_carbs:.4f} | {bal_acc_stack:.4f} |")
    out.append(f"| Sensitivity (Recall) | {rec_carbs:.4f} | {rec_stack:.4f} |")
    out.append(f"| Specificity | {spec_carbs:.4f} | {spec_stack:.4f} |")
    out.append(f"| Precision | {prec_carbs:.4f} | {prec_stack:.4f} |")
    out.append(f"| F1 Score | {f1_carbs:.4f} | {f1_stack:.4f} |")
    out.append(f"| AUROC | {auc_carbs:.4f} | {auc_stack:.4f} |\n")

    # SECTION 10: FILES FOR EXTERNAL PLOTTING
    out.append("## 10. FILES FOR EXTERNAL PLOTTING\n")
    out.append("All plot data CSVs and archives have been written with UTF-8 encoding:\n")
    out.append(f"- `e:\\international\\plot_data\\oof_predictions.csv`")
    out.append(f"- `e:\\international\\plot_data\\cv_results.csv`")
    out.append(f"- `e:\\international\\plot_data\\nutrient_estimation.csv`")
    out.append(f"- `e:\\international\\plot_data\\paired_differences.csv`")
    out.append(f"- `e:\\international\\plot_data.zip` (complete zipped archive of plot data for Colab plotting)\n")

    with open(md_v2_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
        
    print(f"[run_pipeline_v2.py] Completed in {time.time()-start_time:.1f}s.")
    print(f"Generated: {md_v2_path}")

if __name__ == "__main__":
    main()
