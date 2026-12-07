"""
run_camera_ready_vlm_multifold.py
Resumable multi-fold runner and aggregator for SmolVLM-500M-Instruct nutrient
estimation & downstream glucose prediction (ICICF-2027 Camera-Ready Req 6).

- Reuses completed Outer Fold 1 results (plot_data/req6_vlm_fold1_predictions.csv)
  without re-running or overwriting them.
- Continues SmolVLM inference sequentially across remaining Outer Folds 2..5
  using cached weights in D:\\HF_CACHE (local_files_only=True, native float32),
  saving atomic per-5-meal checkpoints and stopping cleanly within --max-minutes.
- Aggregates all completed folds cleanly into:
    plot_data/req6_vlm_multifold_summary.csv
    plot_data/req6_vlm_multifold_predictions.csv
    plot_data/req6_vlm_checkpoint.json
"""

import argparse
from datetime import datetime
import json
import os
os.environ.setdefault("HF_HOME", r"D:\HF_CACHE")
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
    try:
        m = re.search(r"\{.*?\}", text, re.DOTALL)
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


def atomic_write_csv(df, path):
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def atomic_write_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-minutes", type=float, default=35.0, help="Graceful wall-clock stop budget in minutes.")
    parser.add_argument("--threads", type=int, default=8, help="PyTorch CPU threads.")
    parser.add_argument("--aggregate-only", action="store_true", help="Skip inference and only aggregate completed folds.")
    args = parser.parse_args()

    t0 = time.time()
    torch.set_num_threads(args.threads)
    plot_data_dir = r"e:\international\plot_data"
    os.makedirs(plot_data_dir, exist_ok=True)
    ckpt_path = os.path.join(plot_data_dir, "req6_vlm_checkpoint.json")

    df = pd.read_csv(r"e:\international\data\meals_clean.csv")
    df = df[df["fiber"] <= 100].copy().reset_index(drop=True)
    df_oof = pd.read_csv(os.path.join(plot_data_dir, "extension_oof_predictions.csv"))
    df["fold"] = df_oof["fold"].values

    fold_csv_map = {
        1: os.path.join(plot_data_dir, "req6_vlm_fold1_predictions.csv"),
        2: os.path.join(plot_data_dir, "req6_vlm_fold2_predictions.csv"),
        3: os.path.join(plot_data_dir, "req6_vlm_fold3_predictions.csv"),
        4: os.path.join(plot_data_dir, "req6_vlm_fold4_predictions.csv"),
        5: os.path.join(plot_data_dir, "req6_vlm_fold5_predictions.csv"),
    }

    # Check current status per fold before running
    fold_status = {}
    for f in range(1, 6):
        target_n = int((df["fold"] == f).sum())
        p_csv = fold_csv_map[f]
        if os.path.exists(p_csv):
            cur_df = pd.read_csv(p_csv)
            done_n = int(len(cur_df))
        else:
            done_n = 0
        fold_status[f] = {"target_n": target_n, "done_n": done_n, "complete": done_n >= target_n}
        print(f"Pre-check Fold {f}: {done_n}/{target_n} meals complete={fold_status[f]['complete']}", flush=True)

    stopped_due_to_budget = False
    if not args.aggregate_only and any(not fold_status[f]["complete"] for f in range(2, 6)):
        vlm_id = "HuggingFaceTB/SmolVLM-500M-Instruct"
        print(f"Loading {vlm_id} from HF_HOME={os.environ.get('HF_HOME')} (local_files_only=True, float32)...", flush=True)
        processor = AutoProcessor.from_pretrained(vlm_id, local_files_only=True)
        if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "do_image_splitting"):
            processor.image_processor.do_image_splitting = False
        vlm_model = AutoModelForImageTextToText.from_pretrained(vlm_id, dtype=torch.float32, local_files_only=True)
        vlm_model.eval()
        prompt_txt = (
            "Look at this meal photo and estimate the nutritional content in grams. "
            "Provide integer gram estimates on four lines for Carbohydrates, Protein, Fat, and Fiber."
        )
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_txt}]}]
        formatted_prompt = processor.apply_chat_template(messages, add_generation_prompt=True) + "Carbohydrates:"

        for f in range(2, 6):
            if fold_status[f]["complete"]:
                continue
            df_f = df[df["fold"] == f].copy().reset_index(drop=True)
            p_csv = fold_csv_map[f]
            if os.path.exists(p_csv):
                records = pd.read_csv(p_csv).to_dict("records")
                done_ids = {rec["meal_id"] for rec in records}
            else:
                records = []
                done_ids = set()

            print(f"\n--- Resuming Fold {f} ({len(done_ids)}/{len(df_f)} already done) ---", flush=True)
            for idx, r in df_f.iterrows():
                if r["meal_id"] in done_ids:
                    continue
                if (time.time() - t0) >= args.max_minutes * 60.0:
                    stopped_due_to_budget = True
                    print(f"Wall-clock budget ({args.max_minutes} min) reached cleanly before Fold {f} idx={idx}. Saving checkpoint.", flush=True)
                    break

                t_img = time.time()
                img = Image.open(r["image_path"]).convert("RGB")
                img.thumbnail((512, 512))
                inputs = processor(text=formatted_prompt, images=[img], return_tensors="pt")
                with torch.no_grad():
                    gen_ids = vlm_model.generate(**inputs, max_new_tokens=28, do_sample=False)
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
                done_ids.add(r["meal_id"])

                if len(records) % 5 == 0 or len(records) == len(df_f):
                    atomic_write_csv(pd.DataFrame(records), p_csv)
                    fold_status[f] = {"target_n": len(df_f), "done_n": len(records), "complete": len(records) >= len(df_f)}
                    atomic_write_json({
                        "timestamp": datetime.now().isoformat(timespec="seconds"),
                        "hf_home": os.environ.get("HF_HOME", ""),
                        "last_fold": f,
                        "last_meal_id": r["meal_id"],
                        "folds": {str(k): v for k, v in fold_status.items()},
                    }, ckpt_path)
                    dt = time.time() - t_img
                    print(f"  Fold {f} [{len(records):03d}/{len(df_f)}] {r['meal_id']} ({dt:.1f}s, elapsed {(time.time()-t0)/60:.1f}m) | ok={ok}", flush=True)

            if records:
                atomic_write_csv(pd.DataFrame(records), p_csv)
                fold_status[f] = {"target_n": len(df_f), "done_n": len(records), "complete": len(records) >= len(df_f)}
            if stopped_due_to_budget:
                break

    # Aggregate ALL completed folds cleanly (never falsely presenting partial CV as full 5-fold CV)
    old_cache = np.load(r"e:\international\data\features_cache.npz", allow_pickle=True)
    old_id_to_idx = {mid: i for i, mid in enumerate(list(old_cache["meal_ids"]))}
    v2_indices = [old_id_to_idx[mid] for mid in df["meal_id"]]
    v2_clip = old_cache["image_embeds"][v2_indices].astype(np.float32)
    v2_siglip = np.load(r"e:\international\data\features_siglip.npz", allow_pickle=True)["siglip_embeds"].astype(np.float32)
    mac_all = df[["carbs", "protein", "fat", "fiber"]].values.astype(np.float32)
    glu_all = df[["mean_glucose", "last_glucose", "glucose_slope"]].values.astype(np.float32)
    y_all = df["glucose_rise"].values.astype(np.float32)
    g_all = df["participant_id"].values.astype(str)

    summary_rows = []
    all_pred_frames = []
    completed_folds = [f for f in range(1, 6) if fold_status[f]["complete"]]

    for f in completed_folds:
        df_vlm = pd.read_csv(fold_csv_map[f])
        # Align strictly in df fold meal order
        df_f_ref = df[df["fold"] == f][["meal_id"]].reset_index(drop=True)
        df_vlm = df_f_ref.merge(df_vlm, on="meal_id", how="left")
        df_vlm["fold"] = f
        df_vlm["vlm_precision"] = "qint8" if f == 1 else "float32"

        tr_mask = (df["fold"] != f).values
        te_mask = (df["fold"] == f).values
        df_tr = df[tr_mask]

        # Image-to-nutrient linear baselines strictly fit on Folds != f
        sc_c = StandardScaler()
        clip_mac = Ridge(alpha=1000.0, random_state=42).fit(sc_c.fit_transform(v2_clip[tr_mask]), mac_all[tr_mask]).predict(sc_c.transform(v2_clip[te_mask]))
        sc_s = StandardScaler()
        sig_mac = Ridge(alpha=1000.0, random_state=42).fit(sc_s.fit_transform(v2_siglip[tr_mask]), mac_all[tr_mask]).predict(sc_s.transform(v2_siglip[te_mask]))

        # Downstream XGBoost strictly fit on Folds != f true macros + CGM
        X_f_tr, y_f_tr, g_f_tr = np.hstack([mac_all[tr_mask], glu_all[tr_mask]]), y_all[tr_mask], g_all[tr_mask]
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

        vlm_mac_filled = np.column_stack([
            df_vlm["vlm_carbs"].fillna(float(df_tr["carbs"].mean())).clip(0, 300).values,
            df_vlm["vlm_protein"].fillna(float(df_tr["protein"].mean())).clip(0, 300).values,
            df_vlm["vlm_fat"].fillna(float(df_tr["fat"].mean())).clip(0, 300).values,
            df_vlm["vlm_fiber"].fillna(float(df_tr["fiber"].mean())).clip(0, 100).values,
        ]).astype(np.float32)

        df_vlm["pred_vlm_xgb"] = xgb_oracle.predict(sc_f.transform(np.hstack([vlm_mac_filled, glu_all[te_mask]])))
        df_vlm["pred_true_macros_xgb"] = xgb_oracle.predict(sc_f.transform(np.hstack([mac_all[te_mask], glu_all[te_mask]])))
        df_vlm["pred_clip_deployable"] = df_oof.loc[te_mask, "pred_Image-estimated macros + glucose (fixed)"].values
        df_vlm["pred_siglip_deployable"] = df_oof.loc[te_mask, "pred_Deployable pipeline (SigLIP)"].values
        df_vlm["pred_mean"] = float(y_f_tr.mean())
        df_vlm["pred_glucose_only"] = df_oof.loc[te_mask, "pred_Glucose-only"].values
        df_vlm["pred_carbs_only"] = df_oof.loc[te_mask, "pred_Carbs-only"].values
        df_vlm["clip_carbs_oof"] = clip_mac[:, 0]
        df_vlm["siglip_carbs_oof"] = sig_mac[:, 0]
        df_vlm["clip_protein_oof"] = clip_mac[:, 1]
        df_vlm["siglip_protein_oof"] = sig_mac[:, 1]
        all_pred_frames.append(df_vlm)

    if all_pred_frames:
        df_pool = pd.concat(all_pred_frames, ignore_index=True)
        atomic_write_csv(df_pool, os.path.join(plot_data_dir, "req6_vlm_multifold_predictions.csv"))

        # Compute per-fold and pooled summaries for completed folds
        scopes = [(f"Fold {f} ({'qint8' if f==1 else 'float32'})", df_pool[df_pool["fold"] == f]) for f in completed_folds]
        if len(completed_folds) > 1:
            scopes.append((f"Pooled Completed Folds ({','.join(map(str, completed_folds))}; {len(completed_folds)}/5 folds)", df_pool))

        for scope_lbl, sub in scopes:
            valid = sub["parse_ok"].values == 1
            n_tot = len(sub)
            n_ok = int(valid.sum())
            parse_pct = round(100.0 * n_ok / n_tot, 1)
            yt_c = sub.loc[valid, "true_carbs"].values
            yp_c = np.clip(sub.loc[valid, "vlm_carbs"].values, 0.0, 300.0)
            pr_c = float(pearsonr(yt_c, yp_c)[0]) if np.std(yp_c) > 1e-6 else 0.0
            yt_g = sub["true_rise"].values
            summary_rows.append({
                "Scope": scope_lbl,
                "N_Meals": n_tot,
                "N_Parsed": n_ok,
                "Parse_Rate_Pct": parse_pct,
                "VLM_Carbs_MAE_g": round(float(mean_absolute_error(yt_c, yp_c)), 2),
                "VLM_Carbs_R2": round(float(r2_score(yt_c, yp_c)), 4),
                "VLM_Carbs_r": round(pr_c, 4),
                "CLIP_Carbs_MAE_g": round(float(mean_absolute_error(yt_c, sub.loc[valid, "clip_carbs_oof"].values)), 2),
                "SigLIP_Carbs_MAE_g": round(float(mean_absolute_error(yt_c, sub.loc[valid, "siglip_carbs_oof"].values)), 2),
                "Glucose_PredictMean_MAE": round(float(mean_absolute_error(yt_g, sub["pred_mean"].values)), 2),
                "Glucose_SmolVLM_MAE": round(float(mean_absolute_error(yt_g, sub["pred_vlm_xgb"].values)), 2),
                "Glucose_SmolVLM_R2": round(float(r2_score(yt_g, sub["pred_vlm_xgb"].values)), 4),
                "Glucose_DeployableCLIP_MAE": round(float(mean_absolute_error(yt_g, sub["pred_clip_deployable"].values)), 2),
                "Glucose_DeployableCLIP_R2": round(float(r2_score(yt_g, sub["pred_clip_deployable"].values)), 4),
                "Glucose_TrueMacros_MAE": round(float(mean_absolute_error(yt_g, sub["pred_true_macros_xgb"].values)), 2),
            })

        df_sum = pd.DataFrame(summary_rows)
        atomic_write_csv(df_sum, os.path.join(plot_data_dir, "req6_vlm_multifold_summary.csv"))
        print("\n=== AGGREGATED COMPLETED VLM FOLDS ===")
        print(df_sum.to_string(index=False), flush=True)

    atomic_write_json({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "hf_home": os.environ.get("HF_HOME", ""),
        "completed_folds": completed_folds,
        "stopped_due_to_budget": stopped_due_to_budget,
        "folds": {str(k): v for k, v in fold_status.items()},
    }, ckpt_path)
    print(f"\nFinished in {(time.time()-t0)/60:.1f} min. Fold status: {fold_status}", flush=True)


if __name__ == "__main__":
    main()
