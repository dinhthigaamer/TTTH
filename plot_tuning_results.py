"""plot_tuning_results.py - Ve 2 bieu do minh hoa tinh uu tu cua bo sieu tham so da chon
va phan tich do nhay sieu tham so tren tap val/ RescueNet.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CODE_DIR = Path(__file__).resolve().parent
TUNE_DIR = CODE_DIR / "tuning"


def _load_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _short_label(algo: str, cid: int, is_def: bool, is_win: bool, params: dict) -> str:
    tag = ""
    if is_win and is_def:
        tag = " [Mac dinh ★]"
    elif is_win:
        tag = " [★ Chon]"
    elif is_def:
        tag = " [Mac dinh]"

    if algo in ("NSGA-II", "GA-weighted"):
        bx = "T" if params["block_xover"] else "F"
        cm = "T" if params["corridor_mut"] else "F"
        core = f"pop={params['pop_size']}, pc={params['crossover_prob']:.2f}, pm={params['mutation_prob']:.2f}, blk={bx}, cor={cm}"
    elif algo == "GA":
        core = f"pop={params['pop_size']}, pc={params['crossover_prob']:.2f}, pm={params['mutation_prob']:.2f}"
    elif algo == "MO-ACO":
        core = f"A={params['A']}, q0={params['q0']:.2f}, a={params['alpha']:.2f}, b={params['beta']:.2f}, nb={params['nb']}"
    else:
        core = f"A={params['A']}, q0={params['q0']:.2f}, a={params['alpha']:.2f}, b={params['beta']:.2f}, r={params['rho']:.2f}"
    return f"#{cid}{tag}\n{core}"


def plot_stage2_winners(s2_rows: list[dict], best_params: dict) -> Path:
    algos = ["NSGA-II", "MO-ACO", "ACO", "GA-weighted", "GA"]
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.4), dpi=150)
    axes_flat = axes.ravel()

    for ax, algo in zip(axes_flat[:5], algos):
        sub = [r for r in s2_rows if r["Algo"] == algo]
        win_cid = int(best_params[algo]["winner_cand_id"])
        is_pct = algo in ("ACO", "GA")

        vals = [float(r["fcov_pct_Mean"]) if is_pct else float(r["Score_Mean"]) for r in sub]
        labels = []
        colors = []
        for r in sub:
            cid = int(r["Cand_ID"])
            is_def = r["Is_Default"] == "True"
            is_win = cid == win_cid
            params = json.loads(r["Params_JSON"])
            labels.append(_short_label(algo, cid, is_def, is_win, params))
            if is_win:
                colors.append("#c0392b")
            elif is_def:
                colors.append("#2980b9")
            else:
                colors.append("#95a5a6")

        y = np.arange(len(sub))
        bars = ax.barh(y, vals, color=colors, edgecolor="black", linewidth=0.6, height=0.62)
        ax.invert_yaxis()
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8.0)

        vmin, vmax = min(vals), max(vals)
        span = max(vmax - vmin, vmax * 0.015)
        x_lo = max(0.0, vmin - span * 0.85)
        x_hi = vmax + span * 0.55
        ax.set_xlim(x_lo, x_hi)

        for bar, v, r in zip(bars, vals, sub):
            txt = f"{v:.2f}%" if is_pct else f"{v:.5f}"
            is_win = int(r["Cand_ID"]) == win_cid
            ax.text(
                v + span * 0.04,
                bar.get_y() + bar.get_height() / 2.0,
                txt,
                va="center",
                ha="left",
                fontsize=8.5,
                fontweight="bold" if is_win else "normal",
                color="#c0392b" if is_win else "#2c3e50",
            )

        metric_lbl = "fcov (%) TB tren 18 val" if is_pct else "Hypervolume TB tren 18 val"
        ax.set_xlabel(metric_lbl, fontsize=9.2)
        ax.set_title(f"{algo} — Xep hang Chung ket Vong 2", fontsize=10.8, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.35)

    # Subplot 6: % Cai thien sau tuning
    ax_imp = axes_flat[5]
    imp_algos = ["ACO", "MO-ACO", "NSGA-II", "GA-weighted", "GA"]
    imp_labels = ["ACO", "MO-ACO", "NSGA-II", "GA-\nweighted", "GA"]
    imps = [float(best_params[a]["improvement_pct"]) for a in imp_algos]
    bar_cols = ["#c0392b" if v > 0 else "#2980b9" for v in imps]
    x = np.arange(len(imp_algos))
    b6 = ax_imp.bar(x, imps, color=bar_cols, edgecolor="black", linewidth=0.7, width=0.52)
    ax_imp.set_xticks(x)
    ax_imp.set_xticklabels(imp_labels, fontsize=9.0, fontweight="bold")
    ax_imp.set_ylim(0, max(imps) * 1.25)
    ax_imp.set_ylabel("% Cai thien so voi Mac dinh", fontsize=9.5)
    ax_imp.set_title("Muc cai thien tren tap val sau Tuning (Vong 2)", fontsize=10.8, fontweight="bold")
    ax_imp.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, v in zip(b6, imps):
        lbl = f"+{v:.2f}%" if v > 0 else "0.00%\n(Giu #0)"
        ax_imp.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + max(imps) * 0.03,
            lbl,
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )

    fig.suptitle(
        "Ket qua Tuning Sieu tham so (LHS + Successive Halving) tren tap val RescueNet (18 instances Vong 2)",
        fontsize=13.2,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path = TUNE_DIR / "tuning_stage2_winners.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_stage1_sensitivity(s1_rows: list[dict], best_params: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2), dpi=150)

    # Panel 1: NSGA-II corridor_mut=False vs True
    ax1 = axes[0]
    ns1 = [r for r in s1_rows if r["Algo"] == "NSGA-II"]
    rng = np.random.default_rng(7)
    for r in ns1:
        p = json.loads(r["Params_JSON"])
        cid = int(r["Cand_ID"])
        hv = float(r["HV_Mean"])
        cm = 1.0 if p["corridor_mut"] else 0.0
        xj = cm + float(rng.uniform(-0.14, 0.14))
        is_win2 = cid == int(best_params["NSGA-II"]["winner_cand_id"])
        is_def = r["Is_Default"] == "True"
        if is_win2:
            ax1.scatter(xj, hv, s=160, marker="*", color="#c0392b", edgecolors="black", zorder=6, label="#5 (Chon V2)")
            ax1.annotate("#5 (Chon V2)", (xj, hv), xytext=(8, -6), textcoords="offset points", fontsize=8.5, fontweight="bold", color="#c0392b")
        elif is_def:
            ax1.scatter(xj, hv, s=95, marker="D", color="#2980b9", edgecolors="black", zorder=5, label="#0 (Mac dinh)")
            ax1.annotate("#0 (Mac dinh)", (xj, hv), xytext=(8, 4), textcoords="offset points", fontsize=8.3, fontweight="bold", color="#2980b9")
        elif cid == 15:
            ax1.scatter(xj, hv, s=85, marker="o", color="#e67e22", edgecolors="black", zorder=5)
            ax1.annotate("#15 (Top1 V1)", (xj, hv), xytext=(8, 2), textcoords="offset points", fontsize=8.2, color="#d35400")
        else:
            ax1.scatter(xj, hv, s=65, marker="o", color="#7f8c8d", alpha=0.85, edgecolors="black", linewidths=0.5)

    ax1.axhline(0.031063, color="#7f8c8d", linestyle=":", linewidth=1.1, alpha=0.8)
    ax1.text(0.0, 0.03114, "8/8 bo tat corridor_mut\nket cung o seed (0.03106)", ha="center", va="bottom", fontsize=8.0, color="#555555")
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["corridor_mut = False\n(8 ung vien)", "corridor_mut = True\n(8 ung vien)"], fontsize=9.2, fontweight="bold")
    ax1.set_xlim(-0.4, 1.55)
    ax1.set_ylim(0.0308, 0.03325)
    ax1.set_ylabel("Hypervolume TB (Vong 1, 6 val)", fontsize=9.5)
    ax1.set_title("NSGA-II: Vai tro dot bien hanh lang", fontsize=10.8, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.2, loc="upper left")

    # Panel 2: MO-ACO q0 vs HV
    ax2 = axes[1]
    ma1 = [r for r in s1_rows if r["Algo"] == "MO-ACO"]
    win_ma = int(best_params["MO-ACO"]["winner_cand_id"])
    for r in ma1:
        p = json.loads(r["Params_JSON"])
        cid = int(r["Cand_ID"])
        q0, hv = float(p["q0"]), float(r["HV_Mean"])
        is_def = r["Is_Default"] == "True"
        if cid == win_ma:
            ax2.scatter(q0, hv, s=170, marker="*", color="#c0392b", edgecolors="black", zorder=6, label="#5 (Chon, q0=0.93)")
            ax2.annotate("#5 (Chon)", (q0, hv), xytext=(-46, -12), textcoords="offset points", fontsize=8.5, fontweight="bold", color="#c0392b")
        elif is_def:
            ax2.scatter(q0, hv, s=95, marker="D", color="#2980b9", edgecolors="black", zorder=5, label="#0 (Mac dinh, q0=0.70)")
            ax2.annotate("#0 (Mac dinh)", (q0, hv), xytext=(-68, 6), textcoords="offset points", fontsize=8.2, fontweight="bold", color="#2980b9")
        else:
            ax2.scatter(q0, hv, s=65, marker="o", color="#d35400" if hv > 0.03107 else "#95a5a6", edgecolors="black", linewidths=0.5, alpha=0.9)

    ax2.axvline(0.70, color="gray", linestyle="--", linewidth=1.1, alpha=0.7)
    ax2.text(0.50, 0.03116, "q0 < 0.70: ket o seed", ha="center", fontsize=8.2, color="#555555")
    ax2.set_xlim(0.28, 0.98)
    ax2.set_ylim(0.03095, 0.03188)
    ax2.set_xlabel("Xac suat khai thac q0", fontsize=9.5)
    ax2.set_ylabel("Hypervolume TB (Vong 1, 6 val)", fontsize=9.5)
    ax2.set_title("MO-ACO: Nhay manh voi nguong q0", fontsize=10.8, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.2, loc="upper left")

    # Panel 3: ACO q0 vs fcov (colored by beta)
    ax3 = axes[2]
    ac1 = [r for r in s1_rows if r["Algo"] == "ACO"]
    win_ac = int(best_params["ACO"]["winner_cand_id"])
    q0s = [float(json.loads(r["Params_JSON"])["q0"]) for r in ac1]
    betas = [float(json.loads(r["Params_JSON"])["beta"]) for r in ac1]
    fcs = [float(r["fcov_pct_Mean"]) for r in ac1]
    sc = ax3.scatter(q0s, fcs, c=betas, cmap="YlOrRd", s=80, edgecolors="black", linewidths=0.6, zorder=4)
    cb = fig.colorbar(sc, ax=ax3, pad=0.02)
    cb.set_label("Trong so heuristic beta", fontsize=8.8)

    for r in ac1:
        p = json.loads(r["Params_JSON"])
        cid = int(r["Cand_ID"])
        q0, fc = float(p["q0"]), float(r["fcov_pct_Mean"])
        if cid == win_ac:
            ax3.scatter([q0], [fc], s=190, marker="*", color="#c0392b", edgecolors="black", zorder=6)
            ax3.annotate("#12 (Chon V2)\nbeta=3.90", (q0, fc), xytext=(-86, 12), textcoords="offset points", fontsize=8.3, fontweight="bold", color="#c0392b", arrowprops=dict(arrowstyle="-", color="#c0392b", lw=0.8))
        elif r["Is_Default"] == "True":
            ax3.scatter([q0], [fc], s=105, marker="D", facecolors="none", edgecolors="#2980b9", linewidths=2.0, zorder=6)
            ax3.annotate("#0 (Mac dinh)", (q0, fc), xytext=(-14, -22), textcoords="offset points", fontsize=8.2, fontweight="bold", color="#2980b9")
        elif cid == 13:
            ax3.annotate("#13 (Top1 V1)", (q0, fc), xytext=(-64, 8), textcoords="offset points", fontsize=8.0, color="#34495e")

    ax3.set_xlim(0.28, 0.98)
    ax3.set_ylim(20.0, 21.5)
    ax3.set_xlabel("Xac suat khai thac q0", fontsize=9.5)
    ax3.set_ylabel("fcov (%) TB (Vong 1, 6 val)", fontsize=9.5)
    ax3.set_title("ACO: q0 cao + beta lon tang fcov", fontsize=10.8, fontweight="bold")
    ax3.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle(
        "Phan tich do nhay sieu tham so (16 ung vien LHS x 5 thuat toan — Vong 1 tren tap val)",
        fontsize=13.0,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path = TUNE_DIR / "tuning_stage1_sensitivity.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    s1_rows = _load_csv(TUNE_DIR / "tuning_stage1.csv")
    s2_rows = _load_csv(TUNE_DIR / "tuning_stage2.csv")
    best_params = json.loads((TUNE_DIR / "best_params.json").read_text(encoding="utf-8"))

    p1 = plot_stage2_winners(s2_rows, best_params)
    p2 = plot_stage1_sensitivity(s1_rows, best_params)
    print("Saved:", p1)
    print("Saved:", p2)


if __name__ == "__main__":
    main()
