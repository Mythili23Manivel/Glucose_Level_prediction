"""
generate_camera_ready_figures.py
Generates clean, high-resolution (300 DPI) IEEE-style figures from verified CSV results:
  - fig1_pipeline.png: Deployable multimodal + personalized + constrained generative pipeline
  - fig2_mae_benchmark.png: Variant MAE with participant-bootstrap 95% CIs (including PCA, SmolVLM, and Personalization)
  - fig3_paired_diffs_and_variability.png: Paired bootstrap differences (Holm-corrected) & 87-meal standardized breakfast spread
  - fig4_spike_and_iauc.png: Spike operating points (Fixed vs Youden vs Spec>=0.70) & iAUC secondary target consistency
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
})


def make_fig1(out_dir):
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec="#334155", tc="#0f172a", fs=8):
        p = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
                                   facecolor=fc, edgecolor=ec, linewidth=1.1)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="medium")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.2))

    # Top branch: Photo -> CLIP/SigLIP -> Ridge
    box(0.15, 2.65, 1.45, 0.85, "Meal Photo", "#ffedd5", "#ea580c")
    box(1.95, 2.65, 2.1, 0.85, "Frozen Encoder\nCLIP (512-d) / SigLIP\n[or SmolVLM Zero-Shot]", "#fed7aa", "#ea580c", fs=7.5)
    box(4.4, 2.65, 1.7, 0.85, "Ridge (OOF)\n4 Macronutrients", "#ffedd5", "#ea580c")

    # Bottom branch: CGM -> 3 features
    box(0.15, 0.55, 1.45, 0.85, "CGM Stream\n(30 min pre-meal)", "#dbeafe", "#2563eb")
    box(1.95, 0.55, 2.1, 0.85, "Glucose Trend (3-d)\nMean, G₀, Slope", "#bfdbfe", "#2563eb")
    box(4.4, 0.55, 1.7, 0.85, "Personalization\nPrior-Meal Residual\n(EB Shrinkage)", "#e0e7ff", "#4f46e5", fs=7.5)

    # Stacker & Outputs
    box(6.5, 1.55, 1.45, 1.0, "XGBoost\nStacker\n→ ΔG & Alert", "#d1fae5", "#059669", fs=8)
    box(8.3, 1.55, 1.55, 1.0, "Generative Layer\n(0.5B / 1.5B /\nVerified Template)", "#f3e8ff", "#7c3aed", fs=7.5)

    arrow(1.68, 3.07, 1.87, 3.07)
    arrow(4.13, 3.07, 4.32, 3.07)
    arrow(1.68, 0.97, 1.87, 0.97)
    arrow(4.13, 0.97, 4.32, 0.97)
    arrow(6.18, 2.95, 6.42, 2.25)
    ax.annotate("", xy=(6.42, 1.98), xytext=(3.0, 1.48),
                arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.1, connectionstyle="arc3,rad=-0.12"))
    arrow(6.18, 1.05, 6.42, 1.75)
    arrow(8.03, 2.05, 8.22, 2.05)

    ax.set_title("Deployable Photo-to-Guidance Pipeline with Optional Prior-Meal Calibration & Template Constraints", pad=6, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig1_pipeline.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_fig2(out_dir, plot_data_dir):
    df_cv = pd.read_csv(os.path.join(plot_data_dir, "all_cv_results_consolidated.csv"))
    df_pca = pd.read_csv(os.path.join(plot_data_dir, "req6_pca_linear_probe_results.csv"))
    df_pers = pd.read_csv(os.path.join(plot_data_dir, "req5_personalization_results.csv"))

    rows = [
        ("Predict mean", df_cv, "Predict mean", "No image, no nutrition"),
        ("Glucose only (XGB)", df_cv, "Glucose-only", "No image, no nutrition"),
        ("Carbs only (oracle)", df_cv, "Carbs-only", "Logged nutrition (oracle)"),
        ("CLIP only (Ridge)", df_cv, "Image-only (Ridge)", "Uses image"),
        ("CLIP + glucose (XGB)", df_cv, "Image+glucose (XGB)", "Uses image"),
        ("CLIP PCA-16 + glucose (XGB)", df_pca, "CLIP PCA-16 + glucose (XGB)", "Uses image"),
        ("SigLIP + glucose (XGB)", df_cv, "SigLIP+glucose (XGB)", "Uses image"),
        ("Deployable, CLIP", df_cv, "Image-estimated macros + glucose (fixed)", "Uses image"),
        ("Deployable, SigLIP", df_cv, "Deployable pipeline (SigLIP)", "Uses image"),
        ("Full fusion, CLIP (XGB)", df_cv, "Full fusion (XGB)", "Uses image"),
        ("Raw tabular + glucose (oracle)", df_cv, "Raw tabular + glucose (XGB)", "Logged nutrition (oracle)"),
        ("MiniLM + glucose (oracle)", df_cv, "Text+macros+glucose (no image)", "Logged nutrition (oracle)"),
        ("Personalized Deployable CLIP*", df_pers, "Personalized Deployable CLIP (EB shrunk residual)", "Personalized (meals >=6)"),
        ("Personalized Raw + glu (oracle)*", df_pers, "Personalized Raw tabular + glucose (EB shrunk residual)", "Personalized (meals >=6)"),
    ]

    labels, maes, lows, highs, cats = [], [], [], [], []
    for lbl, src, key, cat in rows:
        if "MAE (mg/dL)" in src.columns:
            r = src[src["Model"] == key].iloc[0]
            mae_v = float(r["MAE (mg/dL)"])
            ci_l, ci_h = float(r["CI_Low"]), float(r["CI_High"])
        else:
            r = src[src["Variant"] == key].iloc[0]
            mae_v = float(r["MAE"])
            ci_l = float(r["CI Low"] if "CI Low" in r else r["CI_Low"])
            ci_h = float(r["CI High"] if "CI High" in r else r["CI_High"])
        labels.append(lbl)
        maes.append(mae_v)
        lows.append(max(0.0, mae_v - ci_l))
        highs.append(max(0.0, ci_h - mae_v))
        cats.append(cat)

    color_map = {
        "No image, no nutrition": "#64748b",
        "Uses image": "#ea580c",
        "Logged nutrition (oracle)": "#2563eb",
        "Personalized (meals >=6)": "#059669",
    }
    colors = [color_map[c] for c in cats]

    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, maes, xerr=[lows, highs], color=colors, alpha=0.88, capsize=2.5, ecolor="#1e293b", height=0.68)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(18, 39.5)
    ax.set_xlabel("MAE (mg/dL), 5-fold participant-grouped CV (95% bootstrap CI)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for i, m in enumerate(maes):
        ax.text(m + highs[i] + 0.3, i, f"{m:.1f}", va="center", fontsize=7.5, fontweight="bold")

    handles = [patches.Patch(color=v, label=k, alpha=0.88) for k, v in color_map.items()]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True, fontsize=7.5)
    ax.set_title("Postprandial Rise MAE Across Modalities, PCA, and Personalization", pad=34)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig2_mae_benchmark.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_fig3(out_dir, plot_data_dir):
    df_mt = pd.read_csv(os.path.join(plot_data_dir, "req8_paired_multiple_testing.csv"))
    # Select key comparisons
    keep = [
        "Full fusion (CLIP, XGB) vs Text+macros+glucose",
        "CLIP PCA-16+raw+glu vs Raw tabular+glu",
        "SigLIP PCA-16+raw+glu vs Raw tabular+glu",
        "Raw tabular+glu vs MiniLM+glu",
        "Deployable (CLIP) vs Carbs-only",
        "Deployable SigLIP vs CLIP",
        "Deployable (CLIP) vs Glucose-only",
        "Raw tabular+glu vs Raw tabular (no glu)",
        "Raw tabular+glu vs Carbs-only",
        "Deployable (CLIP) vs Predict mean",
    ]
    sub = df_mt[df_mt["Comparison"].isin(keep)].copy()
    sub["ord"] = sub["Comparison"].apply(lambda x: keep.index(x))
    sub = sub.sort_values("ord").reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.6), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Left: Paired bootstrap diffs with Holm indicator
    y_pos = np.arange(len(sub))
    diffs = sub["Delta_MAE"].values
    ci_lows, ci_highs = [], []
    for s in sub["CI_95"]:
        l, h = s.strip("[]").split(",")
        ci_lows.append(float(l))
        ci_highs.append(float(h))
    xerr_l = diffs - np.array(ci_lows)
    xerr_h = np.array(ci_highs) - diffs
    cols = ["#0d9488" if sig == "Yes" else "#94a3b8" for sig in sub["Sig_Holm_0.05"]]

    ax1.axvline(0.0, color="#334155", linestyle="--", linewidth=1.0)
    for i in range(len(sub)):
        sig = sub["Sig_Holm_0.05"].iloc[i]
        mcol = "#0d9488" if sig == "Yes" else "#64748b"
        ax1.errorbar(diffs[i], i, xerr=[[xerr_l[i]], [xerr_h[i]]], fmt="o",
                     color=mcol, ecolor=cols[i], elinewidth=2.2, capsize=3, markersize=4.5)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(sub["Comparison"], fontsize=7.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Paired ΔMAE (A − B, mg/dL; left = A better)")
    ax1.set_title("Paired Differences (Teal = Holm p < 0.05)", fontsize=9)
    ax1.grid(axis="x", linestyle=":", alpha=0.4)

    # Right: Standardized breakfast heterogeneity across 44 participants (87 meals)
    df_meals = pd.read_csv(r"e:\international\data\meals_clean.csv")
    df_meals = df_meals[df_meals["fiber"] <= 100].copy()
    bio = pd.read_csv(r"e:\international\CGMacros_dateshifted365\CGMacros\bio.csv")
    bio["participant_id"] = bio["subject"].apply(lambda x: f"CGMacros-{x:03d}")
    bio["health_group"] = bio["A1c PDL (Lab)"].apply(lambda a: "Healthy" if a < 5.7 else ("Prediabetes" if a <= 6.4 else "T2D"))
    sb = df_meals[(df_meals["carbs"].between(65, 67)) & (df_meals["protein"].between(21, 23)) & (df_meals["fat"].between(41, 43)) & (df_meals["fiber"].between(-1, 1))]
    sb = pd.merge(sb, bio[["participant_id", "health_group"]], on="participant_id")
    p_means = sb.groupby(["participant_id", "health_group"])["glucose_rise"].mean().reset_index().sort_values("glucose_rise")

    hg_cols = {"Healthy": "#059669", "Prediabetes": "#d97706", "T2D": "#dc2626"}
    ax2.scatter(np.arange(len(p_means)), p_means["glucose_rise"], c=[hg_cols[h] for h in p_means["health_group"]], s=20, alpha=0.85)
    ax2.axhline(p_means["glucose_rise"].mean(), color="#334155", linestyle="--", lw=1.0, label=f"Mean {p_means['glucose_rise'].mean():.1f} mg/dL")
    ax2.set_xlabel("Sorted participants (n=44, 87 meals)")
    ax2.set_ylabel("Mean ΔG on standardized breakfast (mg/dL)")
    ax2.set_title("Inter-Individual Spread on Identical Meal", fontsize=9)
    handles = [patches.Patch(color=c, label=k) for k, c in hg_cols.items()]
    ax2.legend(handles=handles, loc="upper left", fontsize=7, frameon=True)
    ax2.grid(linestyle=":", alpha=0.4)

    plt.subplots_adjust(wspace=0.30)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig3_paired_diffs_and_variability.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_fig4(out_dir, plot_data_dir):
    df_sp = pd.read_csv(os.path.join(plot_data_dir, "req7_spike_operating_points.csv"))
    dep = df_sp[df_sp["Model"] == "Deployable (CLIP)"]
    raw = df_sp[df_sp["Model"] == "Raw tabular + glucose (XGB)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.0))

    # Left: Spike operating point trade-off for Deployable CLIP vs Raw Tabular
    ops = ["Fixed (>=40 mg/dL)", "Tuned (Youden J)", "Tuned (Spec>=0.70)"]
    short_ops = ["Fixed\n(40 mg/dL)", "Youden J\n(53 mg/dL)", "Spec≥0.70\n(55 mg/dL)"]
    x = np.arange(len(ops))
    w = 0.25
    sens = [float(dep[dep["Operating_Point"] == o]["Sensitivity"].iloc[0]) for o in ops]
    spec = [float(dep[dep["Operating_Point"] == o]["Specificity"].iloc[0]) for o in ops]
    prec = [float(dep[dep["Operating_Point"] == o]["Precision"].iloc[0]) for o in ops]

    ax1.bar(x - w, sens, width=w, label="Sensitivity", color="#2563eb")
    ax1.bar(x, spec, width=w, label="Specificity", color="#ea580c")
    ax1.bar(x + w, prec, width=w, label="Precision", color="#059669")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_ops)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Score")
    ax1.set_title("Deployable CLIP Spike Operating Points")
    ax1.legend(loc="upper right", fontsize=7)
    ax1.grid(axis="y", linestyle=":", alpha=0.4)

    # Right: Secondary target iAUC/120 vs Peak Rise R² comparison
    df_iauc = pd.read_csv(os.path.join(plot_data_dir, "req9_iauc_results.csv"))
    df_cv = pd.read_csv(os.path.join(plot_data_dir, "all_cv_results_consolidated.csv"))
    pairs = [
        ("Glucose only", "Glucose-only", "Glucose-only (XGB)"),
        ("Carbs only", "Carbs-only", "Carbs-only (XGB)"),
        ("Deployable CLIP", "Image-estimated macros + glucose (fixed)", "Deployable (CLIP)"),
        ("Full fusion CLIP", "Full fusion (XGB)", "Full fusion (CLIP, XGB)"),
        ("Raw tabular + glu", "Raw tabular + glucose (XGB)", "Raw tabular + glucose (XGB)"),
        ("MiniLM + glu", "Text+macros+glucose (no image)", "MiniLM nutrition + glucose (XGB)"),
    ]
    lbls = [p[0] for p in pairs]
    r2_peak = [float(df_cv[df_cv["Variant"] == p[1]]["R2"].iloc[0]) for p in pairs]
    r2_iauc = [float(df_iauc[df_iauc["Variant"] == p[2]]["R2"].iloc[0]) for p in pairs]
    x2 = np.arange(len(lbls))
    ax2.bar(x2 - 0.18, r2_peak, width=0.35, label="Peak ΔG R²", color="#3b82f6")
    ax2.bar(x2 + 0.18, r2_iauc, width=0.35, label="2-h iAUC/120 R²", color="#8b5cf6")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(lbls, rotation=22, ha="right", fontsize=7.5)
    ax2.set_ylim(0, 0.35)
    ax2.set_ylabel("5-Fold GroupKFold R²")
    ax2.set_title("Consistency Across Peak ΔG vs. 2-h iAUC")
    ax2.legend(loc="upper left", fontsize=7)
    ax2.grid(axis="y", linestyle=":", alpha=0.4)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig4_spike_and_iauc.png"), dpi=300, bbox_inches="tight")
    plt.close()


def main():
    out_dir = r"e:\international\figures"
    plot_data_dir = r"e:\international\plot_data"
    os.makedirs(out_dir, exist_ok=True)
    make_fig1(out_dir)
    make_fig2(out_dir, plot_data_dir)
    make_fig3(out_dir, plot_data_dir)
    make_fig4(out_dir, plot_data_dir)
    print("Generated all 4 camera-ready figures in", out_dir)


if __name__ == "__main__":
    main()
