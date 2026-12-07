"""
run_camera_ready_vlm.py
Addresses ICICF-2027 Camera-Ready Requirement 6b:
  - Evaluates a small generative Vision-Language Model (SmolVLM-500M-Instruct)
    directly on meal photographs for zero-shot macronutrient estimation
    (carbs, protein, fat, fiber).
  - Benchmarks on Fold 1 (9 participants, 277 meals) against CLIP-Ridge and SigLIP-Ridge
    on the exact same out-of-fold meals.
  - Feeds zero-shot VLM-estimated macros + 3 pre-meal CGM features into an XGBoost
    predictor trained strictly on Folds 2-5 (zero participant leakage) to evaluate
    end-to-end VLM-to-glucose performance.
"""

import json
import os
import re
import time
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
import xgboost as xgb


def parse_macros_from_text(text):
    """
    Extracts carbs, protein, fat, fiber from VLM JSON or fallback regex.
    Returns (carbs, protein, fat, fiber, parsed_ok).
    """
    # Try JSON first
    try:
        m = re.search(r'\{.*?\}', text, re.DOTALL)
        if m:
            obj = json.loads(m.group(0))
            norm = {str(k).lower(): v for k, v in obj.items()}
            c = norm.get("carbs_g", norm.get("carbs", norm.get("carbohydrates", norm.get("carbohydrate"))))
            p = norm.get("protein_g", norm.get("protein"))
            f = norm.get("fat_g", norm.get("fat"))
            fb = norm.get("fiber_g", norm.get("fiber", norm.get("dietary_fiber", 0.0)))
            if c is not None and p is not None and f is not None:
                return float(c), float(p), float(f), float(fb if fb is not None else 0.0), True
    except Exception:
        pass

    # Fallback regex key-value extraction
    def find_num(keys):
        for k in keys:
            m = re.search(rf'{k}["\']?\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)', text, re.IGNORECASE)
            if m:
                return float(m.group(1))
        return None

    c = find_num(["carbs_g", "carbohydrates", "carbohydrate", "carbs"])
    p = find_num(["protein_g", "protein"])
    f = find_num(["fat_g", "fat"])
    fb = find_num(["fiber_g", "fibre_g", "fiber", "fibre"])
    if c is not None and p is not None and f is not None:
        return c, p, f, (fb if fb is not None else 0.0), True
    return np.nan, np.nan, np.nan, np.nan, False


def main():
    t0 = time.time()
    torch.set_num_threads(os.cpu_count() or 4)
    plot_data_dir = r"e:\international\plot_data"
    os.makedirs(plot_data_dir, exist_ok=True)

    print("=" * 75, flush=True)
    print("GlucoCopilot Camera-Ready VLM Nutrient Estimation (SmolVLM-500M-Instruct)", flush=True)
    print("=" * 75, flush=True)

    # 1. Load clean dataset & fold assignments
    df = pd.read_csv(r"e:\international\data\meals_clean.csv")
    df = df[df["fiber"] <= 100].copy().reset_index(drop=True)
    df_oof = pd.read_csv(os.path.join(plot_data_dir, "extension_oof_predictions.csv"))
    df["fold"] = df_oof["fold"].values

    # Evaluate on Outer Fold 1 (9 participants, 277 meals)
    df_f1 = df[df["fold"] == 1].copy().reset_index(drop=True)
    print(f"Evaluating VLM on Outer Fold 1: {len(df_f1)} meals across {df_f1['participant_id'].nunique()} participants.", flush=True)

    # 2. Load SmolVLM-500M-Instruct offline (native float32)
    vlm_id = "HuggingFaceTB/SmolVLM-500M-Instruct"
    print(f"Loading {vlm_id} (offline native float32)...", flush=True)
    processor = AutoProcessor.from_pretrained(vlm_id, local_files_only=True)
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "do_image_splitting"):
        processor.image_processor.do_image_splitting = False
    vlm_model = AutoModelForImageTextToText.from_pretrained(vlm_id, dtype=torch.float32, local_files_only=True)
    vlm_model.eval()
    vlm_q = vlm_model
    print(f"Loaded {vlm_id} (float32) in {time.time() - t0:.1f}s.", flush=True)

    prompt_txt = (
        "Look at this meal photo and estimate the nutritional content in grams. "
        "Provide integer gram estimates on four lines for Carbohydrates, Protein, Fat, and Fiber."
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt_txt},
            ],
        }
    ]
    formatted_prompt = processor.apply_chat_template(messages, add_generation_prompt=True) + "Carbohydrates:"

    vlm_out_csv = os.path.join(plot_data_dir, "req6_vlm_fold1_predictions.csv")
    records = []

    for idx, r in df_f1.iterrows():
        t_img = time.time()
        img = Image.open(r["image_path"]).convert("RGB")
        # Resize large photos so max dimension <= 512 px for bounded visual token memory/runtime
        img.thumbnail((512, 512))

        inputs = processor(text=formatted_prompt, images=[img], return_tensors="pt")
        with torch.no_grad():
            gen_ids = vlm_q.generate(**inputs, max_new_tokens=28, do_sample=False)
        in_len = inputs["input_ids"].shape[1]
        raw_resp = "Carbohydrates:" + processor.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)[0].strip()

        c_p, p_p, f_p, fb_p, ok = parse_macros_from_text(raw_resp)
        records.append({
            "meal_id": r["meal_id"],
            "participant_id": r["participant_id"],
            "true_carbs": float(r["carbs"]),
            "true_protein": float(r["protein"]),
            "true_fat": float(r["fat"]),
            "true_fiber": float(r["fiber"]),
            "true_rise": float(r["glucose_rise"]),
            "vlm_carbs": c_p,
            "vlm_protein": p_p,
            "vlm_fat": f_p,
            "vlm_fiber": fb_p,
            "parse_ok": int(ok),
            "raw_response": raw_resp,
        })

        if (idx + 1) % 10 == 0 or idx < 3:
            dt = time.time() - t_img
            print(f"  [{idx+1:03d}/{len(df_f1)}] {r['meal_id']} ({dt:.1f}s, total {time.time()-t0:.0f}s) | ok={ok} | raw={raw_resp[:70]}", flush=True)
            pd.DataFrame(records).to_csv(vlm_out_csv, index=False)

    df_vlm = pd.DataFrame(records)
    df_vlm.to_csv(vlm_out_csv, index=False)

    parse_rate = float(df_vlm["parse_ok"].mean() * 100.0)
    print(f"\nSmolVLM Parse Success Rate on Fold 1 ({len(df_vlm)} meals): {parse_rate:.1f}%", flush=True)

    # Impute failed parses with training-fold mean (Folds 2-5) ONLY for downstream glucose comparison,
    # while reporting nutrient accuracy strictly on valid parsed predictions (and with fallback)
    df_tr = df[df["fold"] != 1].copy().reset_index(drop=True)
    tr_means = {
        "carbs": float(df_tr["carbs"].mean()),
        "protein": float(df_tr["protein"].mean()),
        "fat": float(df_tr["fat"].mean()),
        "fiber": float(df_tr["fiber"].mean()),
    }

    # Compute CLIP-Ridge & SigLIP-Ridge Fold 1 macro estimates for apples-to-apples comparison on exact Fold 1
    old_cache = np.load(r"e:\international\data\features_cache.npz", allow_pickle=True)
    old_id_to_idx = {mid: i for i, mid in enumerate(list(old_cache["meal_ids"]))}
    v2_indices = [old_id_to_idx[mid] for mid in df["meal_id"]]
    v2_clip = old_cache["image_embeds"][v2_indices].astype(np.float32)
    v2_siglip = np.load(r"e:\international\data\features_siglip.npz", allow_pickle=True)["siglip_embeds"].astype(np.float32)

    tr_mask = (df["fold"] != 1).values
    te_mask = (df["fold"] == 1).values
    mac_all = df[["carbs", "protein", "fat", "fiber"]].values.astype(np.float32)

    sc_c = StandardScaler()
    clip_mac_f1 = Ridge(alpha=1000.0, random_state=42).fit(sc_c.fit_transform(v2_clip[tr_mask]), mac_all[tr_mask]).predict(sc_c.transform(v2_clip[te_mask]))
    sc_s = StandardScaler()
    sig_mac_f1 = Ridge(alpha=1000.0, random_state=42).fit(sc_s.fit_transform(v2_siglip[tr_mask]), mac_all[tr_mask]).predict(sc_s.transform(v2_siglip[te_mask]))

    valid_mask = df_vlm["parse_ok"].values == 1
    nut_comp_rows = []
    for i, (nut_lbl, vlm_col, true_col) in enumerate([
        ("Carbohydrates", "vlm_carbs", "true_carbs"),
        ("Protein", "vlm_protein", "true_protein"),
        ("Fat", "vlm_fat", "true_fat"),
        ("Dietary Fiber", "vlm_fiber", "true_fiber"),
    ]):
        y_t_val = df_vlm.loc[valid_mask, true_col].values
        y_vlm_val = np.clip(df_vlm.loc[valid_mask, vlm_col].values, 0.0, 300.0)
        y_clip_val = clip_mac_f1[valid_mask, i]
        y_sig_val = sig_mac_f1[valid_mask, i]

        for mname, y_p in [
            ("SmolVLM-500M (Zero-Shot)", y_vlm_val),
            ("CLIP-Ridge (Fold 1 OOF)", y_clip_val),
            ("SigLIP-Ridge (Fold 1 OOF)", y_sig_val),
        ]:
            pr_val, _ = pearsonr(y_t_val, y_p) if np.std(y_p) > 1e-6 else (0.0, 1.0)
            nut_comp_rows.append({
                "Nutrient": nut_lbl,
                "Model": mname,
                "N_Evaluated": int(valid_mask.sum()),
                "MAE_g": round(float(mean_absolute_error(y_t_val, y_p)), 2),
                "RMSE_g": round(float(np.sqrt(mean_squared_error(y_t_val, y_p))), 2),
                "R2": round(float(r2_score(y_t_val, y_p)), 4),
                "Pearson_r": round(float(pr_val), 4),
            })

    df_nut_comp = pd.DataFrame(nut_comp_rows)
    df_nut_comp.to_csv(os.path.join(plot_data_dir, "req6_vlm_nutrient_comparison_fold1.csv"), index=False)
    print("\nFold 1 Nutrient Estimation Comparison (SmolVLM vs CLIP-Ridge vs SigLIP-Ridge):")
    print(df_nut_comp.to_string(index=False), flush=True)

    # Downstream Glucose Prediction on Fold 1:
    # Train XGBoost on Folds 2-5 true macros + pre-meal glucose (tuning depth via inner GroupKFold on Folds 2-5),
    # then evaluate on Fold 1 using (a) True Macros, (b) SmolVLM-estimated Macros, (c) CLIP-Ridge Macros, (d) Glucose-only, (e) Predict Mean
    glu_all = df[["mean_glucose", "last_glucose", "glucose_slope"]].values.astype(np.float32)
    y_all = df["glucose_rise"].values.astype(np.float32)
    g_all = df["participant_id"].values.astype(str)

    X_f_tr = np.hstack([mac_all[tr_mask], glu_all[tr_mask]])
    y_f_tr = y_all[tr_mask]
    g_f_tr = g_all[tr_mask]
    inner_gkf = GroupKFold(n_splits=4)
    best_d, best_mae_in = 2, 1e9
    for d in [2, 3, 4, 6]:
        fmaes = []
        for itr, ival in inner_gkf.split(X_f_tr, y_f_tr, groups=g_f_tr):
            sc_in = StandardScaler()
            m_in = xgb.XGBRegressor(max_depth=d, n_estimators=100, learning_rate=0.05, random_state=42, n_jobs=-1)
            m_in.fit(sc_in.fit_transform(X_f_tr[itr]), y_f_tr[itr])
            fmaes.append(mean_absolute_error(y_f_tr[ival], m_in.predict(sc_in.transform(X_f_tr[ival]))))
        if np.mean(fmaes) < best_mae_in:
            best_mae_in, best_d = np.mean(fmaes), d

    sc_f = StandardScaler()
    xgb_oracle = xgb.XGBRegressor(max_depth=best_d, n_estimators=100, learning_rate=0.05, random_state=42, n_jobs=-1)
    xgb_oracle.fit(sc_f.fit_transform(X_f_tr), y_f_tr)

    vlm_mac_f1_filled = np.column_stack([
        df_vlm["vlm_carbs"].fillna(tr_means["carbs"]).clip(0, 300).values,
        df_vlm["vlm_protein"].fillna(tr_means["protein"]).clip(0, 300).values,
        df_vlm["vlm_fat"].fillna(tr_means["fat"]).clip(0, 300).values,
        df_vlm["vlm_fiber"].fillna(tr_means["fiber"]).clip(0, 100).values,
    ]).astype(np.float32)

    y_f1_true = y_all[te_mask]
    g_f1_models = [
        ("Predict mean (Fold 1)", np.full_like(y_f1_true, y_f_tr.mean())),
        ("Glucose-only (Fold 1 OOF)", df_oof.loc[te_mask, "pred_Glucose-only"].values),
        ("Carbs-only (Fold 1 OOF)", df_oof.loc[te_mask, "pred_Carbs-only"].values),
        ("Deployable CLIP (Fold 1 OOF)", df_oof.loc[te_mask, "pred_Image-estimated macros + glucose (fixed)"].values),
        ("Deployable SigLIP (Fold 1 OOF)", df_oof.loc[te_mask, "pred_Deployable pipeline (SigLIP)"].values),
        ("SmolVLM-500M macros + glucose (Zero-Shot -> XGB)", xgb_oracle.predict(sc_f.transform(np.hstack([vlm_mac_f1_filled, glu_all[te_mask]])))),
        ("True 4 macros + glucose (Oracle -> XGB)", xgb_oracle.predict(sc_f.transform(np.hstack([mac_all[te_mask], glu_all[te_mask]])))),
    ]
    glu_comp_rows = []
    for lbl, pred_f1 in g_f1_models:
        glu_comp_rows.append({
            "Model": lbl,
            "Fold1_N": len(y_f1_true),
            "MAE": round(float(mean_absolute_error(y_f1_true, pred_f1)), 2),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_f1_true, pred_f1))), 2),
            "R2": round(float(r2_score(y_f1_true, pred_f1)), 4),
        })
    df_glu_comp = pd.DataFrame(glu_comp_rows)
    df_glu_comp.to_csv(os.path.join(plot_data_dir, "req6_vlm_glucose_fold1.csv"), index=False)
    print("\nFold 1 Downstream Glucose Prediction Comparison:")
    print(df_glu_comp.to_string(index=False), flush=True)
    print(f"VLM evaluation finished in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
