"""
run_camera_ready_track1.py
Addresses ICICF-2027 Camera-Ready Requirements 4, 5, 6 (PCA/linear probe), 7, 8, 9, and 10 (fold release):
  - Req 4: Audit Condition B hypoglycemia warnings against actual pre-meal G0 & slope
  - Req 5: Standardized breakfast verification + chronological person-specific calibration baseline
  - Req 6a: Dimensionality reduction (PCA k=8,16,32,64) and 1-D OOF linear-probe tests for CLIP & SigLIP
  - Req 7: Tuned spike-alert operating points (Youden's J & target specificity >= 0.70, inner-OOF tuned)
  - Req 8: Multiple-testing correction (Holm-Bonferroni & Benjamini-Hochberg FDR) on paired bootstrap comparisons
  - Req 9: Secondary target (2-hour positive iAUC) + bias analysis & sensitivity run on 233 overlap-excluded meals
  - Req 10: Public export of participant-level and meal-level GroupKFold assignments

All experiments use strict offline/local data and zero subject leakage.
"""

import os
import time
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, chi2_contingency, pearsonr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    mean_absolute_error, mean_squared_error, precision_score,
    r2_score, recall_score, roc_auc_score, roc_curve
)
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import xgboost as xgb


def compute_metrics(y_true, y_pred):
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return mae, rmse, r2


def tune_ridge_inner(X_tr, y_tr, groups_tr, alphas=(0.1, 1.0, 10.0, 100.0, 500.0, 1000.0, 2000.0, 5000.0)):
    inner_gkf = GroupKFold(n_splits=4)
    best_alpha = alphas[0]
    best_val_mae = float("inf")
    for a in alphas:
        fold_maes = []
        for in_tr, in_val in inner_gkf.split(X_tr, y_tr, groups=groups_tr):
            scaler = StandardScaler()
            X_in_tr = scaler.fit_transform(X_tr[in_tr])
            X_in_val = scaler.transform(X_tr[in_val])
            clf = Ridge(alpha=a, random_state=42)
            clf.fit(X_in_tr, y_tr[in_tr])
            fold_maes.append(mean_absolute_error(y_tr[in_val], clf.predict(X_in_val)))
        avg_mae = float(np.mean(fold_maes))
        if avg_mae < best_val_mae:
            best_val_mae = avg_mae
            best_alpha = a
    return best_alpha


def tune_xgboost_inner(X_tr, y_tr, groups_tr, depths=(2, 3, 4, 6)):
    inner_gkf = GroupKFold(n_splits=4)
    best_depth = depths[0]
    best_val_mae = float("inf")
    for d in depths:
        fold_maes = []
        for in_tr, in_val in inner_gkf.split(X_tr, y_tr, groups=groups_tr):
            scaler = StandardScaler()
            X_in_tr = scaler.fit_transform(X_tr[in_tr])
            X_in_val = scaler.transform(X_tr[in_val])
            model = xgb.XGBRegressor(max_depth=d, n_estimators=100, learning_rate=0.05, random_state=42, n_jobs=-1)
            model.fit(X_in_tr, y_tr[in_tr])
            fold_maes.append(mean_absolute_error(y_tr[in_val], model.predict(X_in_val)))
        avg_mae = float(np.mean(fold_maes))
        if avg_mae < best_val_mae:
            best_val_mae = avg_mae
            best_depth = d
    return best_depth


def compute_participant_bootstrap_ci(y_true, y_pred, groups, n_boot=1000, seed=42):
    unique_p = np.unique(groups)
    n_p = len(unique_p)
    rng = np.random.RandomState(seed)
    p_to_idx = {p: np.where(groups == p)[0] for p in unique_p}
    boot_maes = []
    for _ in range(n_boot):
        sample_p = rng.choice(unique_p, size=n_p, replace=True)
        boot_idx = np.concatenate([p_to_idx[p] for p in sample_p])
        boot_maes.append(np.mean(np.abs(y_true[boot_idx] - y_pred[boot_idx])))
    ci_low, ci_high = np.percentile(boot_maes, [2.5, 97.5])
    return float(ci_low), float(ci_high)


def run_group_kfold_eval(X, y, groups, model_type, n_splits=5, pca_dims=None, img_end_idx=None):
    """
    Runs 5-fold outer GroupKFold with 4-fold inner tuning.
    If pca_dims is specified, applies StandardScaler + PCA(pca_dims) strictly inside each fold
    to columns [0:img_end_idx] before concatenating remaining tabular/glucose columns.
    """
    gkf = GroupKFold(n_splits=n_splits)
    oof_preds = np.zeros(len(y), dtype=np.float32)
    fold_maes, fold_rmses, fold_r2s = [], [], []
    for tr, te in gkf.split(X, y, groups=groups):
        X_tr, y_tr, g_tr = X[tr], y[tr], groups[tr]
        X_te, y_te = X[te], y[te]

        if pca_dims is not None and img_end_idx is not None:
            sc_img = StandardScaler()
            img_tr_s = sc_img.fit_transform(X_tr[:, :img_end_idx])
            img_te_s = sc_img.transform(X_te[:, :img_end_idx])
            pca = PCA(n_components=pca_dims, random_state=42)
            img_tr_p = pca.fit_transform(img_tr_s)
            img_te_p = pca.transform(img_te_s)
            X_tr_use = np.hstack([img_tr_p, X_tr[:, img_end_idx:]]) if img_end_idx < X_tr.shape[1] else img_tr_p
            X_te_use = np.hstack([img_te_p, X_te[:, img_end_idx:]]) if img_end_idx < X_te.shape[1] else img_te_p
        else:
            X_tr_use = X_tr
            X_te_use = X_te

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr_use)
        X_te_s = scaler.transform(X_te_use)

        if model_type == "mean":
            pred_te = np.full_like(y_te, fill_value=y_tr.mean(), dtype=np.float32)
        elif model_type == "ridge":
            alpha = tune_ridge_inner(X_tr_use, y_tr, g_tr)
            clf = Ridge(alpha=alpha, random_state=42)
            clf.fit(X_tr_s, y_tr)
            pred_te = clf.predict(X_te_s)
        elif model_type == "xgboost":
            depth = tune_xgboost_inner(X_tr_use, y_tr, g_tr)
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
        "oof_preds": oof_preds,
    }


def compute_positive_iauc(times_min, glucose_vals, g0):
    """
    Computes positive incremental area under the curve (iAUC) over [0, 120] min
    above baseline g0 using exact piecewise-linear zero-crossing trapezoidal integration.
    Returns (iauc_mg_min_dl, mean_inc_mg_dl).
    """
    t_arr = np.concatenate([[0.0], times_min])
    d_arr = np.concatenate([[0.0], glucose_vals - g0])

    iauc = 0.0
    for i in range(len(t_arr) - 1):
        t1, t2 = t_arr[i], t_arr[i + 1]
        d1, d2 = d_arr[i], d_arr[i + 1]
        dt = t2 - t1
        if dt <= 0:
            continue
        if d1 >= 0 and d2 >= 0:
            iauc += 0.5 * (d1 + d2) * dt
        elif d1 > 0 and d2 < 0:
            t_cross = dt * (d1 / (d1 - d2))
            iauc += 0.5 * d1 * t_cross
        elif d1 < 0 and d2 > 0:
            t_cross = dt * (d2 / (d2 - d1))
            iauc += 0.5 * d2 * t_cross
    mean_inc = iauc / 120.0
    return float(iauc), float(mean_inc)


def holm_bonferroni(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj


def benjamini_hochberg(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_min = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = (m / (rank + 1)) * pvals[idx]
        running_min = min(running_min, val)
        adj[idx] = min(1.0, running_min)
    return adj


def main():
    t0_all = time.time()
    plot_data_dir = r"e:\international\plot_data"
    os.makedirs(plot_data_dir, exist_ok=True)
    raw_data_dir = r"e:\international\CGMacros_dateshifted365\CGMacros"

    print("=" * 75, flush=True)
    print("GlucoCopilot Camera-Ready Track 1 Experiments", flush=True)
    print("=" * 75, flush=True)

    # ------------------------------------------------------------------
    # 0. LOAD CLEAN DATASET & ALIGNED CACHES
    # ------------------------------------------------------------------
    df = pd.read_csv(r"e:\international\data\meals_clean.csv")
    df = df[df["fiber"] <= 100].copy().reset_index(drop=True)

    def clean_mtype(mt):
        s = str(mt).lower().strip()
        if s in ["snacks", "snack 1"]:
            return "snack"
        return s

    df["meal_type"] = df["meal_type"].apply(clean_mtype)

    bio_df = pd.read_csv(os.path.join(raw_data_dir, "bio.csv"))
    bio_df["participant_id"] = bio_df["subject"].apply(lambda x: f"CGMacros-{x:03d}")

    def classify_hg(a1c):
        if a1c < 5.7:
            return "Healthy"
        elif a1c <= 6.4:
            return "Prediabetes"
        return "T2D"

    bio_df["health_group"] = bio_df["A1c PDL (Lab)"].apply(classify_hg)
    df = pd.merge(df, bio_df[["participant_id", "health_group", "A1c PDL (Lab)"]], on="participant_id", how="left")

    old_cache = np.load(r"e:\international\data\features_cache.npz", allow_pickle=True)
    old_id_to_idx = {mid: idx for idx, mid in enumerate(list(old_cache["meal_ids"]))}
    v2_indices = [old_id_to_idx[mid] for mid in df["meal_id"]]
    v2_clip = old_cache["image_embeds"][v2_indices].astype(np.float32)

    v2_siglip = np.load(r"e:\international\data\features_siglip.npz", allow_pickle=True)["siglip_embeds"].astype(np.float32)
    v2_minilm = np.load(r"e:\international\data\features_minilm_v2.npz")["text_embeds"].astype(np.float32)

    v2_y = df["glucose_rise"].values.astype(np.float32)
    v2_groups = df["participant_id"].values.astype(str)
    v2_macros = df[["carbs", "protein", "fat", "fiber"]].values.astype(np.float32)
    v2_glucose = df[["mean_glucose", "last_glucose", "glucose_slope"]].values.astype(np.float32)
    v2_calories = df["calories"].values.reshape(-1, 1).astype(np.float32)
    mtype_dummies = pd.get_dummies(df["meal_type"])[["breakfast", "dinner", "lunch", "snack"]].values.astype(np.float32)
    raw_tabular_9d = np.hstack([v2_macros, v2_calories, mtype_dummies])
    raw_tabular_12d = np.hstack([raw_tabular_9d, v2_glucose])
    v2_txt_macros = np.hstack([v2_minilm, v2_macros])

    df_oof_all = pd.read_csv(os.path.join(plot_data_dir, "extension_oof_predictions.csv"))
    gkf = GroupKFold(n_splits=5)

    # ------------------------------------------------------------------
    # REQ 10: EXPORT PUBLIC FOLD ASSIGNMENTS
    # ------------------------------------------------------------------
    print("\n[Req 10] Exporting deterministic GroupKFold assignments...", flush=True)
    fold_ids = np.zeros(len(df), dtype=int)
    for f_idx, (_, te) in enumerate(gkf.split(v2_clip, v2_y, groups=v2_groups)):
        fold_ids[te] = f_idx + 1
    df["fold"] = fold_ids
    assert np.array_equal(df["fold"].values, df_oof_all["fold"].values), "Fold mismatch!"

    meal_folds_df = df[["meal_id", "participant_id", "fold", "timestamp", "health_group", "meal_type"]].copy()
    meal_folds_df.to_csv(os.path.join(plot_data_dir, "meal_fold_assignments.csv"), index=False)

    part_folds_df = (
        df.groupby(["participant_id", "fold", "health_group", "A1c PDL (Lab)"])
        .size()
        .reset_index(name="n_meals")
        .sort_values(["fold", "participant_id"])
    )
    part_folds_df.to_csv(os.path.join(plot_data_dir, "participant_fold_assignments.csv"), index=False)
    print(f"  Saved participant_fold_assignments.csv ({len(part_folds_df)} participants) & meal_fold_assignments.csv ({len(meal_folds_df)} meals).", flush=True)

    # ------------------------------------------------------------------
    # REQ 4: CONDITION B HYPOGLYCEMIA WARNING ROOT-CAUSE AUDIT
    # ------------------------------------------------------------------
    print("\n[Req 4] Auditing Condition B hypoglycemia warnings vs pre-meal glucose...", flush=True)
    df_gen = pd.read_csv(os.path.join(plot_data_dir, "generative_diet_guidance_all.csv"))
    cond_b = df_gen[df_gen["condition"] == "B"].copy()
    cond_b["has_hypo"] = cond_b["generated_guidance"].str.contains("hypoglyc", case=False, na=False)
    cond_b["falling_label"] = cond_b["prompt_input"].str.contains("Falling", na=False)
    cond_b["rising_label"] = cond_b["prompt_input"].str.contains("Rising", na=False)

    hypo_summary = {
        "n_meals": len(cond_b),
        "g0_mean": float(cond_b["g0"].mean()),
        "g0_std": float(cond_b["g0"].std()),
        "g0_median": float(cond_b["g0"].median()),
        "g0_q25": float(cond_b["g0"].quantile(0.25)),
        "g0_q75": float(cond_b["g0"].quantile(0.75)),
        "g0_min": float(cond_b["g0"].min()),
        "g0_max": float(cond_b["g0"].max()),
        "n_g0_lt_70": int((cond_b["g0"] < 70.0).sum()),
        "n_g0_lt_80": int((cond_b["g0"] < 80.0).sum()),
        "n_cond_b_hypo_warnings": int(cond_b["has_hypo"].sum()),
        "pct_cond_b_hypo_warnings": float(cond_b["has_hypo"].mean() * 100.0),
        "n_hypo_when_rising": int((cond_b["has_hypo"] & cond_b["rising_label"]).sum()),
        "n_rising_total": int(cond_b["rising_label"].sum()),
        "n_hypo_when_falling": int((cond_b["has_hypo"] & cond_b["falling_label"]).sum()),
        "n_falling_total": int(cond_b["falling_label"].sum()),
        "g0_mean_warned": float(cond_b.loc[cond_b["has_hypo"], "g0"].mean()),
        "g0_min_warned": float(cond_b.loc[cond_b["has_hypo"], "g0"].min()),
        "g0_mean_not_warned": float(cond_b.loc[~cond_b["has_hypo"], "g0"].mean()),
        "all_1375_n_g0_lt_70": int((df["last_glucose"] < 70.0).sum()),
        "all_1375_g0_min": float(df["last_glucose"].min()),
    }
    pd.DataFrame([hypo_summary]).to_csv(os.path.join(plot_data_dir, "req4_cond_b_hypo_audit.csv"), index=False)
    print(f"  60-meal G0: mean={hypo_summary['g0_mean']:.1f}, min={hypo_summary['g0_min']:.1f}, max={hypo_summary['g0_max']:.1f}, G0<70: {hypo_summary['n_g0_lt_70']}/60", flush=True)
    print(f"  Condition B hypo warnings: {hypo_summary['n_cond_b_hypo_warnings']}/60 ({hypo_summary['pct_cond_b_hypo_warnings']:.1f}%), min G0 among warned={hypo_summary['g0_min_warned']:.1f}", flush=True)

    # ------------------------------------------------------------------
    # REQ 5: STANDARDIZED MEAL VERIFICATION & PERSON-SPECIFIC CALIBRATION
    # ------------------------------------------------------------------
    print("\n[Req 5] Verifying standardized study breakfast & person-specific calibration baseline...", flush=True)
    sb = df[
        (df["carbs"].between(65, 67)) &
        (df["protein"].between(21, 23)) &
        (df["fat"].between(41, 43)) &
        (df["fiber"].between(-1, 1))
    ].copy()
    print(f"  Standardized breakfast: {len(sb)} meals, {sb['participant_id'].nunique()} participants, calories unique={sb['calories'].unique().tolist()}", flush=True)

    df_sorted = df.copy()
    df_sorted["ts_dt"] = pd.to_datetime(df_sorted["timestamp"])
    df_sorted = df_sorted.sort_values(["participant_id", "ts_dt"]).reset_index(drop=True)

    pred_map_raw = dict(zip(df_oof_all["meal_id"], df_oof_all["pred_Raw tabular + glucose (XGB)"]))
    pred_map_minilm = dict(zip(df_oof_all["meal_id"], df_oof_all["pred_Text+macros+glucose (no image)"]))
    pred_map_dep = dict(zip(df_oof_all["meal_id"], df_oof_all["pred_Image-estimated macros + glucose (fixed)"]))
    pred_map_mean = dict(zip(df_oof_all["meal_id"], df_oof_all["pred_Predict mean"]))
    pred_map_carbs = dict(zip(df_oof_all["meal_id"], df_oof_all["pred_Carbs-only"]))

    df_sorted["pred_raw_xgb"] = df_sorted["meal_id"].map(pred_map_raw)
    df_sorted["pred_minilm_xgb"] = df_sorted["meal_id"].map(pred_map_minilm)
    df_sorted["pred_dep_clip"] = df_sorted["meal_id"].map(pred_map_dep)
    df_sorted["pred_pop_mean"] = df_sorted["meal_id"].map(pred_map_mean)
    df_sorted["pred_carbs"] = df_sorted["meal_id"].map(pred_map_carbs)

    df_sorted["meal_order_in_pid"] = df_sorted.groupby("participant_id").cumcount()
    eval_mask = (df_sorted["meal_order_in_pid"] >= 5).values

    p_hist_mean_rise = np.zeros(len(df_sorted), dtype=np.float32)
    p_hist_mean_res_raw = np.zeros(len(df_sorted), dtype=np.float32)
    p_hist_mean_res_dep = np.zeros(len(df_sorted), dtype=np.float32)
    p_hist_count = np.zeros(len(df_sorted), dtype=np.int32)

    for pid, grp in df_sorted.groupby("participant_id"):
        idxs = grp.index.values
        y_vals = grp["glucose_rise"].values
        r_raw = y_vals - grp["pred_raw_xgb"].values
        r_dep = y_vals - grp["pred_dep_clip"].values
        for pos in range(1, len(idxs)):
            idx_cur = idxs[pos]
            p_hist_count[idx_cur] = pos
            p_hist_mean_rise[idx_cur] = float(np.mean(y_vals[:pos]))
            p_hist_mean_res_raw[idx_cur] = float(np.mean(r_raw[:pos]))
            p_hist_mean_res_dep[idx_cur] = float(np.mean(r_dep[:pos]))

    pers_oof_mean_only = p_hist_mean_rise[eval_mask]
    pers_oof_raw_unshrunk = (df_sorted["pred_raw_xgb"].values + p_hist_mean_res_raw)[eval_mask]
    pers_oof_dep_unshrunk = (df_sorted["pred_dep_clip"].values + p_hist_mean_res_dep)[eval_mask]

    pers_oof_raw_shrunk = np.zeros(len(df_sorted), dtype=np.float32)
    pers_oof_dep_shrunk = np.zeros(len(df_sorted), dtype=np.float32)
    pers_oof_mean_shrunk = np.zeros(len(df_sorted), dtype=np.float32)
    lam_grid = [0.0, 2.0, 5.0, 10.0, 15.0, 25.0]
    for f_id in range(1, 6):
        tr_m = (df_sorted["fold"].values != f_id) & eval_mask
        te_m = (df_sorted["fold"].values == f_id) & eval_mask
        best_l_raw, best_mae_raw = 0.0, 1e9
        best_l_dep, best_mae_dep = 0.0, 1e9
        best_l_mean, best_mae_mean = 0.0, 1e9
        for lam in lam_grid:
            w_tr = p_hist_count[tr_m] / (p_hist_count[tr_m] + lam + 1e-9)
            m_r = mean_absolute_error(df_sorted["glucose_rise"].values[tr_m], df_sorted["pred_raw_xgb"].values[tr_m] + w_tr * p_hist_mean_res_raw[tr_m])
            if m_r < best_mae_raw:
                best_mae_raw, best_l_raw = m_r, lam
            m_d = mean_absolute_error(df_sorted["glucose_rise"].values[tr_m], df_sorted["pred_dep_clip"].values[tr_m] + w_tr * p_hist_mean_res_dep[tr_m])
            if m_d < best_mae_dep:
                best_mae_dep, best_l_dep = m_d, lam
            m_m = mean_absolute_error(df_sorted["glucose_rise"].values[tr_m], (1 - w_tr) * df_sorted["pred_pop_mean"].values[tr_m] + w_tr * p_hist_mean_rise[tr_m])
            if m_m < best_mae_mean:
                best_mae_mean, best_l_mean = m_m, lam

        w_te_r = p_hist_count[te_m] / (p_hist_count[te_m] + best_l_raw + 1e-9)
        w_te_d = p_hist_count[te_m] / (p_hist_count[te_m] + best_l_dep + 1e-9)
        w_te_m = p_hist_count[te_m] / (p_hist_count[te_m] + best_l_mean + 1e-9)
        pers_oof_raw_shrunk[te_m] = df_sorted["pred_raw_xgb"].values[te_m] + w_te_r * p_hist_mean_res_raw[te_m]
        pers_oof_dep_shrunk[te_m] = df_sorted["pred_dep_clip"].values[te_m] + w_te_d * p_hist_mean_res_dep[te_m]
        pers_oof_mean_shrunk[te_m] = (1 - w_te_m) * df_sorted["pred_pop_mean"].values[te_m] + w_te_m * p_hist_mean_rise[te_m]

    y_eval = df_sorted["glucose_rise"].values[eval_mask]
    g_eval = df_sorted["participant_id"].values[eval_mask]

    pers_candidates = [
        ("Population mean (held-out meals >=6)", df_sorted["pred_pop_mean"].values[eval_mask]),
        ("Carbs-only (held-out meals >=6)", df_sorted["pred_carbs"].values[eval_mask]),
        ("Person-specific prior mean (unshrunk)", pers_oof_mean_only),
        ("Person-specific prior mean (EB shrunk)", pers_oof_mean_shrunk[eval_mask]),
        ("Global Deployable CLIP (no personalization)", df_sorted["pred_dep_clip"].values[eval_mask]),
        ("Personalized Deployable CLIP (unshrunk residual)", pers_oof_dep_unshrunk),
        ("Personalized Deployable CLIP (EB shrunk residual)", pers_oof_dep_shrunk[eval_mask]),
        ("Global Raw tabular + glucose (no personalization)", df_sorted["pred_raw_xgb"].values[eval_mask]),
        ("Personalized Raw tabular + glucose (unshrunk residual)", pers_oof_raw_unshrunk),
        ("Personalized Raw tabular + glucose (EB shrunk residual)", pers_oof_raw_shrunk[eval_mask]),
    ]
    pers_rows = []
    for pname, ppred in pers_candidates:
        m, r, r2 = compute_metrics(y_eval, ppred)
        ci_l, ci_h = compute_participant_bootstrap_ci(y_eval, ppred, g_eval, n_boot=1000)
        pers_rows.append({
            "Model": pname,
            "N_Eval_Meals": int(eval_mask.sum()),
            "N_Participants": int(len(np.unique(g_eval))),
            "MAE (mg/dL)": round(m, 2),
            "RMSE (mg/dL)": round(r, 2),
            "R2": round(r2, 4),
            "CI_Low": round(ci_l, 2),
            "CI_High": round(ci_h, 2),
        })
        print(f"  {pname}: MAE={m:.2f}, RMSE={r:.2f}, R2={r2:.4f}, 95% CI=[{ci_l:.2f}, {ci_h:.2f}]", flush=True)

    rng_p = np.random.RandomState(42)
    u_p = np.unique(g_eval)
    p2i_eval = {p: np.where(g_eval == p)[0] for p in u_p}
    pers_paired_specs = [
        ("Person-specific prior mean (EB shrunk)", "Population mean (held-out meals >=6)", pers_oof_mean_shrunk[eval_mask], df_sorted["pred_pop_mean"].values[eval_mask]),
        ("Personalized Raw tabular + glucose (EB shrunk residual)", "Global Raw tabular + glucose (no personalization)", pers_oof_raw_shrunk[eval_mask], df_sorted["pred_raw_xgb"].values[eval_mask]),
        ("Personalized Deployable CLIP (EB shrunk residual)", "Global Deployable CLIP (no personalization)", pers_oof_dep_shrunk[eval_mask], df_sorted["pred_dep_clip"].values[eval_mask]),
    ]
    pers_diff_rows = []
    for lbl_a, lbl_b, pa, pb in pers_paired_specs:
        diffs = []
        for _ in range(1000):
            sp = rng_p.choice(u_p, size=len(u_p), replace=True)
            bidx = np.concatenate([p2i_eval[p] for p in sp])
            diffs.append(np.mean(np.abs(y_eval[bidx] - pa[bidx])) - np.mean(np.abs(y_eval[bidx] - pb[bidx])))
        ci_l, ci_h = np.percentile(diffs, [2.5, 97.5])
        pers_diff_rows.append({
            "Comparison": f"{lbl_a} vs {lbl_b}",
            "Mean_Diff": round(float(np.mean(diffs)), 2),
            "CI_Low": round(float(ci_l), 2),
            "CI_High": round(float(ci_h), 2),
            "Prop_A_Better": round(float(np.mean(np.array(diffs) < 0)), 4),
        })
        print(f"  Paired Pers Diff ({lbl_a} vs {lbl_b}): {np.mean(diffs):+.2f} [{ci_l:.2f}, {ci_h:.2f}]", flush=True)

    pd.DataFrame(pers_rows).to_csv(os.path.join(plot_data_dir, "req5_personalization_results.csv"), index=False)
    pd.DataFrame(pers_diff_rows).to_csv(os.path.join(plot_data_dir, "req5_personalization_diffs.csv"), index=False)

    # ------------------------------------------------------------------
    # REQ 6a: PCA-REDUCED & 1-D LINEAR-PROBE IMAGE TESTS
    # ------------------------------------------------------------------
    print("\n[Req 6a] Testing PCA-reduced and 1-D linear-probe image features...", flush=True)
    pca_records = []
    pca_oof = {}
    for enc_name, X_img in [("CLIP", v2_clip), ("SigLIP", v2_siglip)]:
        img_dim = X_img.shape[1]
        for k in [8, 16, 32, 64]:
            configs = [
                (f"{enc_name} PCA-{k} only (Ridge)", X_img, "ridge", img_dim, k),
                (f"{enc_name} PCA-{k} only (XGB)", X_img, "xgboost", img_dim, k),
                (f"{enc_name} PCA-{k} + glucose (XGB)", np.hstack([X_img, v2_glucose]), "xgboost", img_dim, k + 3),
                (f"{enc_name} PCA-{k} + raw tabular + glucose (XGB)", np.hstack([X_img, raw_tabular_12d]), "xgboost", img_dim, k + 12),
                (f"{enc_name} PCA-{k} + MiniLM + macros + glucose (XGB)", np.hstack([X_img, v2_txt_macros, v2_glucose]), "xgboost", img_dim, k + 391),
            ]
            for cname, X_c, mtype, eidx, total_dim in configs:
                res = run_group_kfold_eval(X_c, v2_y, v2_groups, model_type=mtype, n_splits=5, pca_dims=k, img_end_idx=eidx)
                ci_l, ci_h = compute_participant_bootstrap_ci(v2_y, res["oof_preds"], v2_groups, n_boot=1000)
                pca_oof[cname] = res["oof_preds"]
                pca_records.append({
                    "Variant": cname,
                    "Encoder": enc_name,
                    "PCA_k": k,
                    "Model": "Ridge" if mtype == "ridge" else "XGBoost",
                    "Dim": total_dim,
                    "MAE": round(res["mae_mean"], 2),
                    "MAE_Std": round(res["mae_std"], 2),
                    "RMSE": round(res["rmse_mean"], 2),
                    "R2": round(res["r2_mean"], 4),
                    "Pooled_MAE": round(float(mean_absolute_error(v2_y, res["oof_preds"])), 2),
                    "CI_Low": round(ci_l, 2),
                    "CI_High": round(ci_h, 2),
                })
                print(f"  {cname}: MAE={res['mae_mean']:.2f}±{res['mae_std']:.2f}, R2={res['r2_mean']:.4f}, CI=[{ci_l:.2f}, {ci_h:.2f}]", flush=True)

        # 1-D linear probe OOF image rise feature fused with glucose or raw tabular + glucose
        lp_glu_oof = np.zeros(len(v2_y), dtype=np.float32)
        lp_raw_oof = np.zeros(len(v2_y), dtype=np.float32)
        lp_glu_maes, lp_glu_rmses, lp_glu_r2s = [], [], []
        lp_raw_maes, lp_raw_rmses, lp_raw_r2s = [], [], []

        for tr, te in gkf.split(X_img, v2_y, groups=v2_groups):
            img_tr, img_te = X_img[tr], X_img[te]
            y_tr, y_te = v2_y[tr], v2_y[te]
            g_tr = v2_groups[tr]
            inner_gkf = GroupKFold(n_splits=4)
            inner_oof_score = np.zeros(len(tr), dtype=np.float32)
            best_alpha = tune_ridge_inner(img_tr, y_tr, g_tr)
            for in_tr, in_val in inner_gkf.split(img_tr, y_tr, groups=g_tr):
                sc_in = StandardScaler()
                r_in = Ridge(alpha=best_alpha, random_state=42).fit(sc_in.fit_transform(img_tr[in_tr]), y_tr[in_tr])
                inner_oof_score[in_val] = r_in.predict(sc_in.transform(img_tr[in_val]))
            sc_out = StandardScaler()
            r_out = Ridge(alpha=best_alpha, random_state=42).fit(sc_out.fit_transform(img_tr), y_tr)
            te_score = r_out.predict(sc_out.transform(img_te))

            X_lp_g_tr = np.hstack([inner_oof_score.reshape(-1, 1), v2_glucose[tr]])
            X_lp_g_te = np.hstack([te_score.reshape(-1, 1), v2_glucose[te]])
            d_g = tune_xgboost_inner(X_lp_g_tr, y_tr, g_tr)
            sc_g = StandardScaler()
            m_g = xgb.XGBRegressor(max_depth=d_g, n_estimators=100, learning_rate=0.05, random_state=42, n_jobs=-1)
            m_g.fit(sc_g.fit_transform(X_lp_g_tr), y_tr)
            p_g = m_g.predict(sc_g.transform(X_lp_g_te))
            lp_glu_oof[te] = p_g
            m1, r1, r21 = compute_metrics(y_te, p_g)
            lp_glu_maes.append(m1); lp_glu_rmses.append(r1); lp_glu_r2s.append(r21)

            X_lp_r_tr = np.hstack([inner_oof_score.reshape(-1, 1), raw_tabular_12d[tr]])
            X_lp_r_te = np.hstack([te_score.reshape(-1, 1), raw_tabular_12d[te]])
            d_r = tune_xgboost_inner(X_lp_r_tr, y_tr, g_tr)
            sc_r = StandardScaler()
            m_r = xgb.XGBRegressor(max_depth=d_r, n_estimators=100, learning_rate=0.05, random_state=42, n_jobs=-1)
            m_r.fit(sc_r.fit_transform(X_lp_r_tr), y_tr)
            p_r = m_r.predict(sc_r.transform(X_lp_r_te))
            lp_raw_oof[te] = p_r
            m2, r2_, r22 = compute_metrics(y_te, p_r)
            lp_raw_maes.append(m2); lp_raw_rmses.append(r2_); lp_raw_r2s.append(r22)

        for cname, oof_v, ms, rs, r2s, dim in [
            (f"{enc_name} 1D-LinearProbe + glucose (XGB)", lp_glu_oof, lp_glu_maes, lp_glu_rmses, lp_glu_r2s, 4),
            (f"{enc_name} 1D-LinearProbe + raw tabular + glucose (XGB)", lp_raw_oof, lp_raw_maes, lp_raw_rmses, lp_raw_r2s, 13),
        ]:
            ci_l, ci_h = compute_participant_bootstrap_ci(v2_y, oof_v, v2_groups, n_boot=1000)
            pca_oof[cname] = oof_v
            pca_records.append({
                "Variant": cname,
                "Encoder": enc_name,
                "PCA_k": 1,
                "Model": "Stacked LinearProbe->XGB",
                "Dim": dim,
                "MAE": round(float(np.mean(ms)), 2),
                "MAE_Std": round(float(np.std(ms)), 2),
                "RMSE": round(float(np.mean(rs)), 2),
                "R2": round(float(np.mean(r2s)), 4),
                "Pooled_MAE": round(float(mean_absolute_error(v2_y, oof_v)), 2),
                "CI_Low": round(ci_l, 2),
                "CI_High": round(ci_h, 2),
            })
            print(f"  {cname}: MAE={np.mean(ms):.2f}±{np.std(ms):.2f}, R2={np.mean(r2s):.4f}, CI=[{ci_l:.2f}, {ci_h:.2f}]", flush=True)

    pd.DataFrame(pca_records).to_csv(os.path.join(plot_data_dir, "req6_pca_linear_probe_results.csv"), index=False)

    # ------------------------------------------------------------------
    # REQ 7: TUNED SPIKE-ALERT OPERATING POINTS (YOUDEN & SPEC=0.70)
    # ------------------------------------------------------------------
    print("\n[Req 7] Evaluating spike-alert operating points (Fixed 40, Tuned Youden, Tuned Spec=0.70)...", flush=True)
    y_spike = (v2_y >= 40.0).astype(int)
    spike_models = [
        ("Carbs-only (XGB)", df_oof_all["pred_Carbs-only"].values),
        ("Deployable (CLIP)", df_oof_all["pred_Image-estimated macros + glucose (fixed)"].values),
        ("Deployable (SigLIP)", df_oof_all["pred_Deployable pipeline (SigLIP)"].values),
        ("Raw tabular + glucose (XGB)", df_oof_all["pred_Raw tabular + glucose (XGB)"].values),
    ]
    spike_rows = []
    for m_label, oof_p in spike_models:
        auroc = float(roc_auc_score(y_spike, oof_p))
        pred_fixed = (oof_p >= 40.0).astype(int)
        pred_youden = np.zeros(len(y_spike), dtype=int)
        pred_spec70 = np.zeros(len(y_spike), dtype=int)
        thr_youden_list, thr_spec70_list = [], []

        for f_id in range(1, 6):
            tr_m = (df_oof_all["fold"].values != f_id)
            te_m = (df_oof_all["fold"].values == f_id)
            fpr, tpr, thrs = roc_curve(y_spike[tr_m], oof_p[tr_m])
            spec = 1.0 - fpr
            j_idx = int(np.argmax(tpr + spec - 1.0))
            thr_y = float(thrs[j_idx])
            valid_s70 = np.where(spec >= 0.70)[0]
            if len(valid_s70) > 0:
                best_s70 = valid_s70[int(np.argmax(tpr[valid_s70]))]
                thr_s70 = float(thrs[best_s70])
            else:
                thr_s70 = float(np.max(thrs))
            thr_youden_list.append(thr_y)
            thr_spec70_list.append(thr_s70)
            pred_youden[te_m] = (oof_p[te_m] >= thr_y).astype(int)
            pred_spec70[te_m] = (oof_p[te_m] >= thr_s70).astype(int)

        for op_name, p_bin, thr_desc in [
            ("Fixed (>=40 mg/dL)", pred_fixed, "40.0"),
            ("Tuned (Youden J)", pred_youden, f"{np.mean(thr_youden_list):.1f}±{np.std(thr_youden_list):.1f}"),
            ("Tuned (Spec>=0.70)", pred_spec70, f"{np.mean(thr_spec70_list):.1f}±{np.std(thr_spec70_list):.1f}"),
        ]:
            acc = float(accuracy_score(y_spike, p_bin))
            bacc = float(balanced_accuracy_score(y_spike, p_bin))
            sens = float(recall_score(y_spike, p_bin, pos_label=1))
            spec_val = float(recall_score(y_spike, p_bin, pos_label=0))
            prec = float(precision_score(y_spike, p_bin, zero_division=0))
            f1 = float(f1_score(y_spike, p_bin, zero_division=0))
            pct_flagged = float(np.mean(p_bin) * 100.0)
            spike_rows.append({
                "Model": m_label,
                "Operating_Point": op_name,
                "Threshold_mg_dL": thr_desc,
                "Flagged_Pct": round(pct_flagged, 1),
                "Accuracy": round(acc, 3),
                "Balanced_Acc": round(bacc, 3),
                "Sensitivity": round(sens, 3),
                "Specificity": round(spec_val, 3),
                "Precision": round(prec, 3),
                "F1": round(f1, 3),
                "AUROC": round(auroc, 3),
            })
            print(f"  {m_label} | {op_name} (thr={thr_desc}): Flagged={pct_flagged:.1f}%, Sens={sens:.3f}, Spec={spec_val:.3f}, Prec={prec:.3f}, BAcc={bacc:.3f}, AUROC={auroc:.3f}", flush=True)

    pd.DataFrame(spike_rows).to_csv(os.path.join(plot_data_dir, "req7_spike_operating_points.csv"), index=False)

    # ------------------------------------------------------------------
    # REQ 9: SECONDARY TARGET (2-HOUR POSITIVE iAUC) & 233 OVERLAP MEALS BIAS
    # ------------------------------------------------------------------
    print("\n[Req 9] Computing 2-hour positive iAUC and auditing the 233 overlap-excluded meals...", flush=True)
    p_dirs = sorted([d for d in os.listdir(raw_data_dir) if os.path.isdir(os.path.join(raw_data_dir, d)) and d.startswith("CGMacros-")])
    iauc_map = {}
    mean_inc_map = {}
    overlap_records = []
    retained_raw_records = []

    for p in p_dirs:
        csv_file = os.path.join(raw_data_dir, p, f"{p}.csv")
        if not os.path.exists(csv_file):
            continue
        raw_df = pd.read_csv(csv_file)
        raw_df.columns = [c.strip() for c in raw_df.columns]
        raw_df["Timestamp"] = pd.to_datetime(raw_df["Timestamp"])
        raw_df = raw_df.sort_values("Timestamp").reset_index(drop=True)
        meal_rows = raw_df[raw_df["Meal Type"].notna() & raw_df["Image path"].notna()].sort_values("Timestamp").reset_index(drop=True)

        for i, r in meal_rows.iterrows():
            t0 = r["Timestamp"]
            img_rel = r["Image path"]
            img_full = os.path.join(raw_data_dir, p, img_rel)
            if not os.path.exists(img_full):
                continue
            mid = f"{p}_{i:03d}"
            is_overlap = (i + 1 < len(meal_rows)) and ((meal_rows.iloc[i + 1]["Timestamp"] - t0).total_seconds() < 7200)

            pre_df = raw_df[(raw_df["Timestamp"] >= t0 - pd.Timedelta(minutes=30)) & (raw_df["Timestamp"] <= t0)]
            post_df = raw_df[(raw_df["Timestamp"] > t0) & (raw_df["Timestamp"] <= t0 + pd.Timedelta(hours=2))]

            pre_g = pre_df["Dexcom GL"].dropna() if "Dexcom GL" in pre_df.columns else pd.Series(dtype=float)
            if len(pre_g) == 0 and "Libre GL" in pre_df.columns:
                pre_g = pre_df["Libre GL"].dropna()
            post_g = post_df["Dexcom GL"].dropna() if "Dexcom GL" in post_df.columns else pd.Series(dtype=float)
            if len(post_g) == 0 and "Libre GL" in post_df.columns:
                post_g = post_df["Libre GL"].dropna()

            valid_cgm = (len(pre_g) >= 15) and (len(post_g) >= 60)
            fib = float(r["Fiber"]) if ("Fiber" in r and pd.notna(r["Fiber"])) else 0.0

            if valid_cgm:
                g0 = float(pre_g.iloc[-1])
                mean_g = float(np.mean(pre_g))
                pre_t = pre_df.loc[pre_g.index, "Timestamp"]
                if len(pre_g) >= 2:
                    mins_pre = (pre_t - pre_t.iloc[0]).dt.total_seconds().values / 60.0
                    slope = float(np.polyfit(mins_pre, pre_g.values, deg=1)[0])
                else:
                    slope = 0.0
                post_t_mins = (post_df.loc[post_g.index, "Timestamp"] - t0).dt.total_seconds().values / 60.0
                iauc_val, mean_inc_val = compute_positive_iauc(post_t_mins, post_g.values, g0)
                rise_val = float(np.max(post_g.values) - g0)
            else:
                g0, mean_g, slope, iauc_val, mean_inc_val, rise_val = np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

            cal = float(r["Calories"]) if pd.notna(r["Calories"]) else 0.0
            carbs = float(r["Carbs"]) if pd.notna(r["Carbs"]) else 0.0
            prot = float(r["Protein"]) if pd.notna(r["Protein"]) else 0.0
            fat = float(r["Fat"]) if pd.notna(r["Fat"]) else 0.0
            mtype = clean_mtype(r["Meal Type"])

            rec = {
                "meal_id": mid,
                "participant_id": p,
                "meal_type": mtype,
                "calories": cal,
                "carbs": carbs,
                "protein": prot,
                "fat": fat,
                "fiber": fib,
                "mean_glucose": mean_g,
                "last_glucose": g0,
                "glucose_slope": slope,
                "glucose_rise": rise_val,
                "iauc": iauc_val,
                "mean_inc_glucose": mean_inc_val,
                "valid_cgm": valid_cgm,
                "is_overlap": is_overlap,
                "image_path": img_full,
            }
            if is_overlap:
                overlap_records.append(rec)
            elif valid_cgm and fib <= 100.0:
                retained_raw_records.append(rec)
                iauc_map[mid] = iauc_val
                mean_inc_map[mid] = mean_inc_val

    df["iauc"] = df["meal_id"].map(iauc_map)
    df["mean_inc_glucose"] = df["meal_id"].map(mean_inc_map)
    assert df["iauc"].notna().all(), "Missing iAUC for clean meals!"

    y_mean_inc = df["mean_inc_glucose"].values.astype(np.float32)
    y_iauc = df["iauc"].values.astype(np.float32)
    print(f"  2-h positive iAUC (mg*min/dL): mean={np.mean(y_iauc):.1f}, SD={np.std(y_iauc):.1f}, median={np.median(y_iauc):.1f}", flush=True)
    print(f"  Mean positive incremental rise (iAUC/120, mg/dL): mean={np.mean(y_mean_inc):.2f}, SD={np.std(y_mean_inc):.2f}, median={np.median(y_mean_inc):.2f}", flush=True)
    pr_target, _ = pearsonr(v2_y, y_mean_inc)
    print(f"  Correlation between peak rise and iAUC/120: Pearson r = {pr_target:.4f}", flush=True)

    iauc_models = [
        ("Predict mean", np.zeros((len(df), 1), dtype=np.float32), "mean", 0),
        ("Glucose-only (XGB)", v2_glucose, "xgboost", 3),
        ("Carbs-only (XGB)", df["carbs"].values.reshape(-1, 1).astype(np.float32), "xgboost", 1),
        ("Raw tabular, no glucose (XGB)", raw_tabular_9d, "xgboost", 9),
        ("Raw tabular + glucose (XGB)", raw_tabular_12d, "xgboost", 12),
        ("MiniLM nutrition + glucose (XGB)", np.hstack([v2_txt_macros, v2_glucose]), "xgboost", 391),
        ("Image-only (CLIP, Ridge)", v2_clip, "ridge", 512),
        ("Image+glucose (CLIP, XGB)", np.hstack([v2_clip, v2_glucose]), "xgboost", 515),
        ("Full fusion (CLIP, XGB)", np.hstack([v2_clip, v2_txt_macros, v2_glucose]), "xgboost", 903),
        ("SigLIP+glucose (XGB)", np.hstack([v2_siglip, v2_glucose]), "xgboost", 771),
        ("Full fusion (SigLIP, XGB)", np.hstack([v2_siglip, v2_txt_macros, v2_glucose]), "xgboost", 1159),
    ]
    iauc_rows = []
    iauc_oof = {}
    for mname, X_m, mtype, dim in iauc_models:
        res = run_group_kfold_eval(X_m, y_mean_inc, v2_groups, model_type=mtype, n_splits=5)
        iauc_oof[mname] = res["oof_preds"]
        ci_l, ci_h = compute_participant_bootstrap_ci(y_mean_inc, res["oof_preds"], v2_groups, n_boot=1000)
        iauc_rows.append({
            "Variant": mname,
            "Dim": dim,
            "MAE_mean_inc (mg/dL)": round(res["mae_mean"], 2),
            "MAE_Std": round(res["mae_std"], 2),
            "RMSE_mean_inc (mg/dL)": round(res["rmse_mean"], 2),
            "R2": round(res["r2_mean"], 4),
            "CI_Low": round(ci_l, 2),
            "CI_High": round(ci_h, 2),
            "iAUC_MAE (mg*min/dL)": round(res["mae_mean"] * 120.0, 1),
        })
        print(f"  [iAUC/120] {mname}: MAE={res['mae_mean']:.2f}±{res['mae_std']:.2f} mg/dL (iAUC MAE={res['mae_mean']*120:.1f}), R2={res['r2_mean']:.4f}, CI=[{ci_l:.2f}, {ci_h:.2f}]", flush=True)

    dep_iauc_oof = np.zeros(len(df), dtype=np.float32)
    dep_iauc_maes, dep_iauc_rmses, dep_iauc_r2s = [], [], []
    for tr, te in gkf.split(v2_clip, y_mean_inc, groups=v2_groups):
        img_tr, img_te = v2_clip[tr], v2_clip[te]
        mac_tr = v2_macros[tr]
        glu_tr, glu_te = v2_glucose[tr], v2_glucose[te]
        y_tr, y_te = y_mean_inc[tr], y_mean_inc[te]
        g_tr = v2_groups[tr]
        inner_gkf = GroupKFold(n_splits=4)
        in_oof_mac = np.zeros_like(mac_tr)
        for in_tr, in_val in inner_gkf.split(img_tr, mac_tr, groups=g_tr):
            sc_in = StandardScaler()
            r_in = Ridge(alpha=1000.0, random_state=42).fit(sc_in.fit_transform(img_tr[in_tr]), mac_tr[in_tr])
            in_oof_mac[in_val] = r_in.predict(sc_in.transform(img_tr[in_val]))
        X_st_tr = np.hstack([in_oof_mac, glu_tr])
        d_st = tune_xgboost_inner(X_st_tr, y_tr, g_tr)
        sc_st = StandardScaler()
        m_st = xgb.XGBRegressor(max_depth=d_st, n_estimators=100, learning_rate=0.05, random_state=42, n_jobs=-1)
        m_st.fit(sc_st.fit_transform(X_st_tr), y_tr)
        sc_out = StandardScaler()
        r_out = Ridge(alpha=1000.0, random_state=42).fit(sc_out.fit_transform(img_tr), mac_tr)
        mac_te_p = r_out.predict(sc_out.transform(img_te))
        p_te = m_st.predict(sc_st.transform(np.hstack([mac_te_p, glu_te])))
        dep_iauc_oof[te] = p_te
        m1, r1, r21 = compute_metrics(y_te, p_te)
        dep_iauc_maes.append(m1); dep_iauc_rmses.append(r1); dep_iauc_r2s.append(r21)
    ci_l, ci_h = compute_participant_bootstrap_ci(y_mean_inc, dep_iauc_oof, v2_groups, n_boot=1000)
    iauc_oof["Deployable (CLIP)"] = dep_iauc_oof
    iauc_rows.append({
        "Variant": "Deployable (CLIP)",
        "Dim": 7,
        "MAE_mean_inc (mg/dL)": round(float(np.mean(dep_iauc_maes)), 2),
        "MAE_Std": round(float(np.std(dep_iauc_maes)), 2),
        "RMSE_mean_inc (mg/dL)": round(float(np.mean(dep_iauc_rmses)), 2),
        "R2": round(float(np.mean(dep_iauc_r2s)), 4),
        "CI_Low": round(ci_l, 2),
        "CI_High": round(ci_h, 2),
        "iAUC_MAE (mg*min/dL)": round(float(np.mean(dep_iauc_maes)) * 120.0, 1),
    })
    print(f"  [iAUC/120] Deployable (CLIP): MAE={np.mean(dep_iauc_maes):.2f}±{np.std(dep_iauc_maes):.2f}, R2={np.mean(dep_iauc_r2s):.4f}, CI=[{ci_l:.2f}, {ci_h:.2f}]", flush=True)
    pd.DataFrame(iauc_rows).to_csv(os.path.join(plot_data_dir, "req9_iauc_results.csv"), index=False)

    odf = pd.DataFrame(overlap_records)
    odf = pd.merge(odf, bio_df[["participant_id", "health_group"]], on="participant_id", how="left")
    rdf = pd.DataFrame(retained_raw_records)
    rdf = pd.merge(rdf, bio_df[["participant_id", "health_group"]], on="participant_id", how="left")

    bias_rows = []
    for col, lbl in [
        ("carbs", "Carbs (g)"), ("protein", "Protein (g)"), ("fat", "Fat (g)"),
        ("fiber", "Fiber (g)"), ("calories", "Calories (kcal)"),
        ("last_glucose", "Pre-meal G0 (mg/dL)"), ("glucose_rise", "Observed rise (mg/dL)"),
        ("mean_inc_glucose", "Mean iAUC/120 (mg/dL)")
    ]:
        v_ret = rdf[col].dropna().values
        v_ov = odf[col].dropna().values
        _, p_mw = mannwhitneyu(v_ret, v_ov, alternative="two-sided")
        bias_rows.append({
            "Feature": lbl,
            "Retained_N": len(v_ret),
            "Retained_Mean_SD": f"{np.mean(v_ret):.1f} ± {np.std(v_ret):.1f}",
            "Retained_Median": round(float(np.median(v_ret)), 1),
            "Overlap_N": len(v_ov),
            "Overlap_Mean_SD": f"{np.mean(v_ov):.1f} ± {np.std(v_ov):.1f}",
            "Overlap_Median": round(float(np.median(v_ov)), 1),
            "MannWhitney_p": f"{p_mw:.4g}",
        })
    pd.DataFrame(bias_rows).to_csv(os.path.join(plot_data_dir, "req9_overlap_bias_numeric.csv"), index=False)

    cat_rows = []
    for col in ["meal_type", "health_group"]:
        ct = pd.DataFrame({
            "Retained_n": rdf[col].value_counts(),
            "Retained_pct": (rdf[col].value_counts(normalize=True) * 100.0).round(1),
            "Overlap_n": odf[col].value_counts(),
            "Overlap_pct": (odf[col].value_counts(normalize=True) * 100.0).round(1),
        }).fillna(0)
        chi2, p_chi, _, _ = chi2_contingency(ct[["Retained_n", "Overlap_n"]].values)
        ct["Category_Group"] = col
        ct["Category"] = ct.index
        ct["Chi2_p"] = f"{p_chi:.4g}"
        cat_rows.append(ct.reset_index(drop=True))
    pd.concat(cat_rows, ignore_index=True).to_csv(os.path.join(plot_data_dir, "req9_overlap_bias_categorical.csv"), index=False)

    ov_valid = odf[(odf["valid_cgm"]) & (odf["fiber"] <= 100.0)].copy()
    sens_df = pd.concat([rdf, ov_valid], ignore_index=True)
    sens_mtype = pd.get_dummies(sens_df["meal_type"])[["breakfast", "dinner", "lunch", "snack"]].values.astype(np.float32)
    sens_macros = sens_df[["carbs", "protein", "fat", "fiber"]].values.astype(np.float32)
    sens_cal = sens_df["calories"].values.reshape(-1, 1).astype(np.float32)
    sens_glu = sens_df[["mean_glucose", "last_glucose", "glucose_slope"]].values.astype(np.float32)
    sens_raw_12d = np.hstack([sens_macros, sens_cal, sens_mtype, sens_glu])
    sens_y = sens_df["glucose_rise"].values.astype(np.float32)
    sens_g = sens_df["participant_id"].values.astype(str)

    sens_rows = []
    for sname, X_s, mtype, dim in [
        ("Predict mean (N=1602 w/ overlaps)", np.zeros((len(sens_df), 1), dtype=np.float32), "mean", 0),
        ("Glucose-only (N=1602 w/ overlaps)", sens_glu, "xgboost", 3),
        ("Carbs-only (N=1602 w/ overlaps)", sens_df["carbs"].values.reshape(-1, 1).astype(np.float32), "xgboost", 1),
        ("Raw tabular + glucose (N=1602 w/ overlaps)", sens_raw_12d, "xgboost", 12),
    ]:
        res = run_group_kfold_eval(X_s, sens_y, sens_g, model_type=mtype, n_splits=5)
        ci_l, ci_h = compute_participant_bootstrap_ci(sens_y, res["oof_preds"], sens_g, n_boot=1000)
        sens_rows.append({
            "Variant": sname,
            "N_Meals": len(sens_df),
            "MAE": round(res["mae_mean"], 2),
            "MAE_Std": round(res["mae_std"], 2),
            "R2": round(res["r2_mean"], 4),
            "CI_Low": round(ci_l, 2),
            "CI_High": round(ci_h, 2),
        })
        print(f"  [Sensitivity N={len(sens_df)}] {sname}: MAE={res['mae_mean']:.2f}±{res['mae_std']:.2f}, R2={res['r2_mean']:.4f}, CI=[{ci_l:.2f}, {ci_h:.2f}]", flush=True)
    pd.DataFrame(sens_rows).to_csv(os.path.join(plot_data_dir, "req9_overlap_sensitivity.csv"), index=False)

    # ------------------------------------------------------------------
    # REQ 8: MULTIPLE-TESTING CORRECTION ON ALL PAIRED BOOTSTRAPS
    # ------------------------------------------------------------------
    print("\n[Req 8] Computing Holm-Bonferroni & Benjamini-Hochberg FDR multiple-testing corrections...", flush=True)
    oof_lookup = {col.replace("pred_", ""): df_oof_all[col].values.astype(np.float32) for col in df_oof_all.columns if col.startswith("pred_")}
    oof_lookup.update(pca_oof)

    all_paired_specs = [
        ("Full fusion (CLIP, XGB) vs Text+macros+glucose", "Full fusion (XGB)", "Text+macros+glucose (no image)"),
        ("Deployable (CLIP) vs Carbs-only", "Image-estimated macros + glucose (fixed)", "Carbs-only"),
        ("Deployable (CLIP) vs Glucose-only", "Image-estimated macros + glucose (fixed)", "Glucose-only"),
        ("Deployable (CLIP) vs Predict mean", "Image-estimated macros + glucose (fixed)", "Predict mean"),
        ("Text+macros+glucose vs Carbs-only", "Text+macros+glucose (no image)", "Carbs-only"),
        ("Image+glucose (CLIP, XGB) vs Glucose-only", "Image+glucose (XGB)", "Glucose-only"),
        ("Full fusion (CLIP, XGB) vs Deployable (CLIP)", "Full fusion (XGB)", "Image-estimated macros + glucose (fixed)"),
        ("Raw tabular+glu vs MiniLM+glu", "Raw tabular + glucose (XGB)", "Text+macros+glucose (no image)"),
        ("Raw+MiniLM+glu vs Raw tabular+glu", "Raw tabular + MiniLM + glucose (XGB)", "Raw tabular + glucose (XGB)"),
        ("Raw tabular+glu vs Carbs-only", "Raw tabular + glucose (XGB)", "Carbs-only"),
        ("Raw tabular+glu vs Raw tabular (no glu)", "Raw tabular + glucose (XGB)", "Raw tabular (no glucose, XGB)"),
        ("SigLIP+glu vs CLIP+glu", "SigLIP+glucose (XGB)", "Image+glucose (XGB)"),
        ("Full fusion SigLIP vs CLIP", "Full fusion (SigLIP, XGB)", "Full fusion (XGB)"),
        ("Deployable SigLIP vs CLIP", "Deployable pipeline (SigLIP)", "Image-estimated macros + glucose (fixed)"),
        ("CLIP PCA-16+raw+glu vs Raw tabular+glu", "CLIP PCA-16 + raw tabular + glucose (XGB)", "Raw tabular + glucose (XGB)"),
        ("CLIP 1D-LP+raw+glu vs Raw tabular+glu", "CLIP 1D-LinearProbe + raw tabular + glucose (XGB)", "Raw tabular + glucose (XGB)"),
        ("SigLIP PCA-16+raw+glu vs Raw tabular+glu", "SigLIP PCA-16 + raw tabular + glucose (XGB)", "Raw tabular + glucose (XGB)"),
        ("CLIP PCA-16+glu vs Glucose-only", "CLIP PCA-16 + glucose (XGB)", "Glucose-only"),
    ]

    unique_p = np.unique(v2_groups)
    n_p = len(unique_p)
    p2i = {p: np.where(v2_groups == p)[0] for p in unique_p}
    rng_mt = np.random.RandomState(42)
    boot_indices = [np.concatenate([p2i[p] for p in rng_mt.choice(unique_p, size=n_p, replace=True)]) for _ in range(1000)]

    mt_rows = []
    raw_pvals = []
    for label, key_a, key_b in all_paired_specs:
        pa = oof_lookup[key_a]
        pb = oof_lookup[key_b]
        diffs = np.array([np.mean(np.abs(v2_y[bidx] - pa[bidx])) - np.mean(np.abs(v2_y[bidx] - pb[bidx])) for bidx in boot_indices])
        mean_d = float(np.mean(diffs))
        ci_l, ci_h = np.percentile(diffs, [2.5, 97.5])
        prop_a_better = float(np.mean(diffs < 0))
        c_le = int(np.sum(diffs <= 0))
        c_ge = int(np.sum(diffs >= 0))
        p_two = float((2 * min(c_le, c_ge) + 1) / (1000 + 1))
        p_two = min(1.0, p_two)
        raw_pvals.append(p_two)
        mt_rows.append({
            "Comparison": label,
            "Delta_MAE": round(mean_d, 2),
            "CI_95": f"[{ci_l:.2f}, {ci_h:.2f}]",
            "Prop_A_Better": round(prop_a_better, 4),
            "Raw_Boot_p": round(p_two, 4),
        })

    p_arr = np.array(raw_pvals)
    holm_p = holm_bonferroni(p_arr)
    bh_q = benjamini_hochberg(p_arr)
    for i, r in enumerate(mt_rows):
        r["Holm_Adj_p"] = round(float(holm_p[i]), 4)
        r["BH_FDR_q"] = round(float(bh_q[i]), 4)
        r["Sig_Holm_0.05"] = "Yes" if holm_p[i] < 0.05 else "No"
        r["Sig_FDR_0.05"] = "Yes" if bh_q[i] < 0.05 else "No"

    df_mt = pd.DataFrame(mt_rows)
    df_mt.to_csv(os.path.join(plot_data_dir, "req8_paired_multiple_testing.csv"), index=False)
    print(df_mt.to_string(index=False), flush=True)

    print(f"\nTrack 1 completed cleanly in {time.time() - t0_all:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
