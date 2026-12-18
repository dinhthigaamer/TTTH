"""run_report_supplements.py - Chay 3 thi nghiem bo sung phuc vu bao cao khoa hoc:
  S1. Do on dinh 20 random seeds (seeds 100..119, max_evals=200) tren 10778 (50x50 & 100x100_bmedium)
  S2. Kiem tra xung dot hai muc tieu & Do nhay p in {5%, 10%, 20%} tren 6 anh dau test/ (50x50 & 100x100_bmedium)
  S3. Case study tren anh RescueNet 10778 (50x50_bmedium, max_evals=600): mat tran Pareto & lo trinh 6 UAV

Luu bang so lieu vao project/code/eval_logs/report_supplements/
va hinh anh vao project/report/figures/.
"""
from __future__ import annotations

import csv
import json
import sys
import time
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore", category=RuntimeWarning)

CODE_DIR = Path(__file__).resolve().parent
PROJ_DIR = CODE_DIR.parent
SUPP_DIR = CODE_DIR / "eval_logs" / "report_supplements"
FIG_DIR = PROJ_DIR / "report" / "figures"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from aco import aco, mo_aco
from common import (
    Instance,
    UAV,
    evaluate,
    high_risk_mask,
    hypervolume_2d,
    igd,
    pareto_filter,
    route_metrics,
)
from ga import ga, ga_scalar, nsga2
from h_first import h_first
from heu_greedy import heu_greedy
from na_greedy import na_greedy
from svrec import svrec
from zigzag import zigzag

META_ORDER = ["ACO", "GA", "GA-weighted", "MO-ACO", "NSGA-II"]
S2_IMGS = ["10778", "10779", "10780", "10781", "10782", "10783"]
P_VALS = [0.05, 0.10, 0.20]


def _instance_from_dict(data: dict) -> Instance:
    g = data["grid"]
    uavs = [
        UAV(
            (int(a["depot"][0]), int(a["depot"][1])),
            float(a["B"]),
            float(a["v_h"]),
            float(a["e_h"]),
            float(a["tau"]),
            float(a["eps"]),
        )
        for a in data["uavs"]
    ]
    return Instance(
        w=np.asarray(g["w"], dtype=float),
        u=float(g["u"]),
        D=float(data["D"]),
        eta=float(data["eta"]),
        uavs=uavs,
    )


def _load_instance(size: str, budget: str, img_id: str) -> Instance:
    zpath = CODE_DIR / f"rescuenet_{size}.zip"
    member = f"rescuenet_{size}/test/K6_{budget}/rescuenet_{img_id}_{size}_K6_{budget}_s42.json"
    with zipfile.ZipFile(zpath) as zf:
        data = json.loads(zf.read(member))
    return _instance_from_dict(data)


def _load_tuned_params() -> dict[str, dict]:
    bp = CODE_DIR / "tuning" / "best_params_val120.json"
    raw = json.loads(bp.read_text(encoding="utf-8"))
    return {k: v["best_params"] for k, v in raw.items()}


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.allclose(a, b):
        return 1.0
    try:
        val = float(wilcoxon(a, b).pvalue)
        return val if np.isfinite(val) else 1.0
    except ValueError:
        return 1.0


# --------------------------------------------------------------------------- #
# S1: 20-Seed Robustness Worker
# --------------------------------------------------------------------------- #
def _run_s1_one(task: tuple[str, int, dict[str, dict], int]) -> list[dict]:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    size, seed, tuned, max_evals = task
    inst = _load_instance(size, "bmedium", "10778")
    H = high_risk_mask(inst, p=0.10)
    seeds = [
        svrec(inst).routes,
        na_greedy(inst).routes,
        heu_greedy(inst).routes,
        h_first(inst, H).routes,
    ]
    cfg = f"{size}_bmedium"
    rows: list[dict] = []

    p_aco = tuned["ACO"]
    p_ga = tuned["GA"]
    p_gw = tuned["GA-weighted"]
    p_ma = tuned["MO-ACO"]
    p_ns = tuned["NSGA-II"]

    runners = [
        (
            "ACO",
            "single",
            lambda: aco(
                inst,
                G=1000,
                A=int(p_aco["A"]),
                q0=float(p_aco["q0"]),
                alpha=float(p_aco["alpha"]),
                beta=float(p_aco["beta"]),
                rho=float(p_aco["rho"]),
                eps_decay=float(p_aco["eps_decay"]),
                seed=seed,
                time_limit=15.0,
                max_evals=max_evals,
            ).routes,
        ),
        (
            "GA",
            "single",
            lambda: ga(
                inst,
                pop_size=int(p_ga["pop_size"]),
                n_generations=1000,
                crossover_prob=float(p_ga["crossover_prob"]),
                mutation_prob=float(p_ga["mutation_prob"]),
                seed=seed,
                time_limit=15.0,
                max_evals=max_evals,
            ).routes,
        ),
        (
            "GA-weighted",
            "single",
            lambda: ga_scalar(
                inst,
                H,
                0.5,
                0.5,
                pop_size=int(p_gw["pop_size"]),
                n_generations=1000,
                crossover_prob=float(p_gw["crossover_prob"]),
                mutation_prob=float(p_gw["mutation_prob"]),
                block_xover=bool(p_gw["block_xover"]),
                corridor_mut=bool(p_gw["corridor_mut"]),
                seed=seed,
                seeds=seeds,
                time_limit=15.0,
                max_evals=max_evals,
            ).routes,
        ),
        (
            "MO-ACO",
            "multi",
            lambda: mo_aco(
                inst,
                H,
                G=1000,
                A=int(p_ma["A"]),
                q0=float(p_ma["q0"]),
                alpha=float(p_ma["alpha"]),
                beta=float(p_ma["beta"]),
                rho=float(p_ma["rho"]),
                eps_decay=float(p_ma["eps_decay"]),
                nb=int(p_ma["nb"]),
                seed=seed,
                seeds=seeds,
                time_limit=15.0,
                max_evals=max_evals,
            ),
        ),
        (
            "NSGA-II",
            "multi",
            lambda: nsga2(
                inst,
                H,
                pop_size=int(p_ns["pop_size"]),
                n_generations=1000,
                crossover_prob=float(p_ns["crossover_prob"]),
                mutation_prob=float(p_ns["mutation_prob"]),
                block_xover=bool(p_ns["block_xover"]),
                corridor_mut=bool(p_ns["corridor_mut"]),
                seed=seed,
                seeds=seeds,
                time_limit=15.0,
                max_evals=max_evals,
            ),
        ),
    ]

    for algo, kind, fn in runners:
        t0 = time.perf_counter()
        if kind == "single":
            routes = fn()
            dt = time.perf_counter() - t0
            ev = evaluate(inst, routes, H)
            pts = np.array([ev["objs"]], dtype=float)
            hv = float(hypervolume_2d(pts))
            fcov_pct = float(ev["f_cov_norm"]) * 100.0
            fben_pct = float(ev["f_ben_norm"]) * 100.0
            front_n = 1
            feas = bool(ev["feasible"])
        else:
            arch, _ = fn()
            dt = time.perf_counter() - t0
            evs = [evaluate(inst, r, H) for _, r in arch.items]
            pts = arch.points()
            hv = float(hypervolume_2d(pts))
            fcov_pct = max(float(e["f_cov_norm"]) for e in evs) * 100.0 if evs else 0.0
            fben_pct = max(float(e["f_ben_norm"]) for e in evs) * 100.0 if evs else 0.0
            front_n = int(len(pareto_filter(pts)))
            feas = bool(evs) and all(bool(e["feasible"]) for e in evs)
        rows.append(
            {
                "Config": cfg,
                "Size": size,
                "img_id": "10778",
                "seed": seed,
                "Algo": algo,
                "Feasible": feas,
                "HV": round(hv, 6),
                "fcov_pct": round(fcov_pct, 4),
                "fben_pct": round(fben_pct, 4),
                "front_size": front_n,
                "Time_s": round(dt, 4),
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# S2: Conflict Check & p-Sensitivity Worker
# --------------------------------------------------------------------------- #
def _run_s2_one(task: tuple[str, str, float, dict[str, dict], int]) -> dict:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    size, img_id, p, tuned, max_evals = task
    inst = _load_instance(size, "bmedium", img_id)
    H = high_risk_mask(inst, p=p)
    sv = evaluate(inst, svrec(inst).routes, H)
    na = evaluate(inst, na_greedy(inst).routes, H)
    he = evaluate(inst, heu_greedy(inst).routes, H)
    hf = evaluate(inst, h_first(inst, H).routes, H)

    seeds = [
        svrec(inst).routes,
        na_greedy(inst).routes,
        heu_greedy(inst).routes,
        h_first(inst, H).routes,
    ]
    p_gw = tuned["GA-weighted"]
    p_ma = tuned["MO-ACO"]
    p_ns = tuned["NSGA-II"]

    # Kiem tra xung dot (Muc 3 mo_rong_TTTH.pdf)
    ind_cov = ga_scalar(
        inst,
        H,
        1.0,
        0.0,
        pop_size=int(p_gw["pop_size"]),
        n_generations=1000,
        crossover_prob=float(p_gw["crossover_prob"]),
        mutation_prob=float(p_gw["mutation_prob"]),
        block_xover=bool(p_gw["block_xover"]),
        corridor_mut=bool(p_gw["corridor_mut"]),
        seed=42,
        seeds=seeds,
        time_limit=12.0,
        max_evals=max_evals,
    )
    ind_ben = ga_scalar(
        inst,
        H,
        0.0,
        1.0,
        pop_size=int(p_gw["pop_size"]),
        n_generations=1000,
        crossover_prob=float(p_gw["crossover_prob"]),
        mutation_prob=float(p_gw["mutation_prob"]),
        block_xover=bool(p_gw["block_xover"]),
        corridor_mut=bool(p_gw["corridor_mut"]),
        seed=42,
        seeds=seeds,
        time_limit=12.0,
        max_evals=max_evals,
    )
    r_cov_on_ben = float(ind_cov.objs[1] / ind_ben.objs[1]) if ind_ben.objs[1] > 0 else 1.0
    r_ben_on_cov = float(ind_ben.objs[0] / ind_cov.objs[0]) if ind_cov.objs[0] > 0 else 1.0
    conflict_real = not (r_cov_on_ben >= 0.95 and r_ben_on_cov >= 0.95)

    ind_ws = ga_scalar(
        inst,
        H,
        0.5,
        0.5,
        pop_size=int(p_gw["pop_size"]),
        n_generations=1000,
        crossover_prob=float(p_gw["crossover_prob"]),
        mutation_prob=float(p_gw["mutation_prob"]),
        block_xover=bool(p_gw["block_xover"]),
        corridor_mut=bool(p_gw["corridor_mut"]),
        seed=42,
        seeds=seeds,
        time_limit=12.0,
        max_evals=max_evals,
    )
    ev_ws = evaluate(inst, ind_ws.routes, H)

    arch_ma, _ = mo_aco(
        inst,
        H,
        G=1000,
        A=int(p_ma["A"]),
        q0=float(p_ma["q0"]),
        alpha=float(p_ma["alpha"]),
        beta=float(p_ma["beta"]),
        rho=float(p_ma["rho"]),
        eps_decay=float(p_ma["eps_decay"]),
        nb=int(p_ma["nb"]),
        seed=42,
        seeds=seeds,
        time_limit=12.0,
        max_evals=max_evals,
    )
    arch_ns, _ = nsga2(
        inst,
        H,
        pop_size=int(p_ns["pop_size"]),
        n_generations=1000,
        crossover_prob=float(p_ns["crossover_prob"]),
        mutation_prob=float(p_ns["mutation_prob"]),
        block_xover=bool(p_ns["block_xover"]),
        corridor_mut=bool(p_ns["corridor_mut"]),
        seed=42,
        seeds=seeds,
        time_limit=12.0,
        max_evals=max_evals,
    )

    pts_sv = np.array([sv["objs"]], dtype=float)
    pts_hf = np.array([hf["objs"]], dtype=float)
    pts_ws = np.array([ev_ws["objs"]], dtype=float)
    pts_ma = arch_ma.points()
    pts_ns = arch_ns.points()
    ref_front = pareto_filter(np.vstack([pts_sv, pts_hf, pts_ws, pts_ma, pts_ns]))

    evs_ma = [evaluate(inst, r, H) for _, r in arch_ma.items]
    evs_ns = [evaluate(inst, r, H) for _, r in arch_ns.items]
    feas_all = (
        bool(sv["feasible"])
        and bool(na["feasible"])
        and bool(he["feasible"])
        and bool(hf["feasible"])
        and bool(ev_ws["feasible"])
        and all(bool(e["feasible"]) for e in evs_ma)
        and all(bool(e["feasible"]) for e in evs_ns)
    )

    return {
        "Size": size,
        "img_id": img_id,
        "p": p,
        "H_cells": int(H.sum()),
        "All_Feasible": feas_all,
        "r_cov_on_ben": r_cov_on_ben,
        "r_ben_on_cov": r_ben_on_cov,
        "conflict_real": conflict_real,
        "SVReC_HV": float(hypervolume_2d(pts_sv)),
        "H-First_HV": float(hypervolume_2d(pts_hf)),
        "GA-weighted_HV": float(hypervolume_2d(pts_ws)),
        "MO-ACO_HV": float(hypervolume_2d(pts_ma)),
        "NSGA-II_HV": float(hypervolume_2d(pts_ns)),
        "MO-ACO_IGD": float(igd(pareto_filter(pts_ma), ref_front)),
        "NSGA-II_IGD": float(igd(pareto_filter(pts_ns), ref_front)),
        "MO-ACO_front": int(len(pareto_filter(pts_ma))),
        "NSGA-II_front": int(len(pareto_filter(pts_ns))),
        "NSGA-II_fcov_pct": max(float(e["f_cov_norm"]) for e in evs_ns) * 100.0,
        "NSGA-II_fben_pct": max(float(e["f_ben_norm"]) for e in evs_ns) * 100.0,
        "MO-ACO_fcov_pct": max(float(e["f_cov_norm"]) for e in evs_ma) * 100.0,
        "MO-ACO_fben_pct": max(float(e["f_ben_norm"]) for e in evs_ma) * 100.0,
        "GA-weighted_fcov_pct": float(ev_ws["f_cov_norm"]) * 100.0,
        "GA-weighted_fben_pct": float(ev_ws["f_ben_norm"]) * 100.0,
    }


def _run_s1(tuned: dict[str, dict]) -> None:
    print("\n=== Running S1: 20-seed Robustness ===", flush=True)
    seeds = list(range(100, 120))
    tasks = [(sz, sd, tuned, 200) for sz in ("50x50", "100x100") for sd in seeds]
    raw_rows: list[dict] = []
    done = 0
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_run_s1_one, t) for t in tasks]
        for fut in as_completed(futs):
            raw_rows.extend(fut.result())
            done += 1
            if done % 10 == 0 or done == len(tasks):
                print(f"  S1 progress: {done}/{len(tasks)} tasks", flush=True)

    raw_rows.sort(key=lambda r: (0 if r["Size"] == "50x50" else 1, r["seed"], META_ORDER.index(r["Algo"])))
    _write_csv(SUPP_DIR / "robustness_20seeds_raw.csv", raw_rows)
    assert all(r["Feasible"] for r in raw_rows), "S1 infeasible found!"

    sum_rows: list[dict] = []
    for sz in ("50x50", "100x100"):
        cfg = f"{sz}_bmedium"
        ns_rows = sorted([r for r in raw_rows if r["Size"] == sz and r["Algo"] == "NSGA-II"], key=lambda r: r["seed"])
        ns_hv = np.array([r["HV"] for r in ns_rows], dtype=float)
        ns_cov = np.array([r["fcov_pct"] for r in ns_rows], dtype=float)

        for algo in META_ORDER:
            sub = sorted([r for r in raw_rows if r["Size"] == sz and r["Algo"] == algo], key=lambda r: r["seed"])
            hvs = np.array([r["HV"] for r in sub], dtype=float)
            covs = np.array([r["fcov_pct"] for r in sub], dtype=float)
            bens = np.array([r["fben_pct"] for r in sub], dtype=float)
            frs = np.array([r["front_size"] for r in sub], dtype=float)
            q25, q75 = np.percentile(hvs, [25, 75])
            sum_rows.append(
                {
                    "Config": cfg,
                    "Algo": algo,
                    "N_Seeds": len(sub),
                    "All_Feasible": all(r["Feasible"] for r in sub),
                    "HV_Mean": round(float(hvs.mean()), 6),
                    "HV_Std": round(float(hvs.std(ddof=1)), 6),
                    "HV_Median": round(float(np.median(hvs)), 6),
                    "HV_IQR": round(float(q75 - q25), 6),
                    "HV_Min": round(float(hvs.min()), 6),
                    "HV_Max": round(float(hvs.max()), 6),
                    "fcov_pct_Mean": round(float(covs.mean()), 3),
                    "fcov_pct_Std": round(float(covs.std(ddof=1)), 3),
                    "fben_pct_Mean": round(float(bens.mean()), 3),
                    "fben_pct_Std": round(float(bens.std(ddof=1)), 3),
                    "front_Mean": round(float(frs.mean()), 2),
                    "p_NSGA2_vs_Algo_HV": 1.0 if algo == "NSGA-II" else round(_safe_wilcoxon(ns_hv, hvs), 8),
                    "p_NSGA2_vs_Algo_fcov": 1.0 if algo == "NSGA-II" else round(_safe_wilcoxon(ns_cov, covs), 8),
                }
            )
    _write_csv(SUPP_DIR / "robustness_20seeds_summary.csv", sum_rows)

    # Ve bieu do 2x2 Boxplot + diem seed
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), dpi=160)
    palette = {
        "ACO": "#9467bd",
        "GA": "#ff7f0e",
        "GA-weighted": "#1f77b4",
        "MO-ACO": "#2ca02c",
        "NSGA-II": "#d62728",
    }
    rng_j = np.random.default_rng(7)
    for row_idx, sz in enumerate(("50x50", "100x100")):
        for col_idx, (metric, ylabel, title_suffix) in enumerate(
            [
                ("HV", "Hypervolume (HV)", "Hypervolume (HV)"),
                ("fcov_pct", "Coverage $f_{\\mathrm{cov}}$ (%)", "Coverage $f_{\\mathrm{cov}}$ (%)"),
            ]
        ):
            ax = axes[row_idx, col_idx]
            data_groups = []
            for algo in META_ORDER:
                vals = [
                    r[metric]
                    for r in raw_rows
                    if r["Size"] == sz and r["Algo"] == algo
                ]
                data_groups.append(vals)
            bp = ax.boxplot(
                data_groups,
                tick_labels=["ACO", "GA", "GA-\nweighted", "MO-ACO", "NSGA-II"],
                patch_artist=True,
                widths=0.52,
                showmeans=True,
                meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="black", markersize=5),
                medianprops=dict(color="black", linewidth=1.6),
            )
            for idx_a, (patch, algo) in enumerate(zip(bp["boxes"], META_ORDER), start=1):
                patch.set_facecolor(palette[algo])
                patch.set_alpha(0.38)
                patch.set_edgecolor(palette[algo])
                patch.set_linewidth(1.5)
                yvals = data_groups[idx_a - 1]
                xj = idx_a + rng_j.uniform(-0.14, 0.14, size=len(yvals))
                ax.scatter(xj, yvals, color=palette[algo], s=18, alpha=0.82, zorder=3)
            ax.set_title(f"{sz}_bmedium — {title_suffix}", fontsize=10.5, fontweight="bold")
            ax.set_ylabel(ylabel, fontsize=9.5)
            ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Độ ổn định qua 20 seed ngẫu nhiên (seeds 100–119, max_evals = 200) — Ảnh 10778",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    p_fig = FIG_DIR / "robustness_20seeds_boxplot.png"
    fig.savefig(p_fig, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved S1 summary & plot: {p_fig}", flush=True)


def _run_s2(tuned: dict[str, dict]) -> None:
    print("\n=== Running S2: Conflict & Sensitivity to p ===", flush=True)
    tasks = [(sz, img, p, tuned, 200) for sz in ("50x50", "100x100") for img in S2_IMGS for p in P_VALS]
    raw: list[dict] = []
    done = 0
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_run_s2_one, t) for t in tasks]
        for fut in as_completed(futs):
            raw.append(fut.result())
            done += 1
            if done % 9 == 0 or done == len(tasks):
                print(f"  S2 progress: {done}/{len(tasks)} tasks", flush=True)

    raw.sort(key=lambda r: (0 if r["Size"] == "50x50" else 1, r["p"], int(r["img_id"])))
    _write_csv(SUPP_DIR / "sensitivity_p_raw.csv", raw)
    assert all(r["All_Feasible"] for r in raw), "S2 infeasible found!"

    sum_rows: list[dict] = []
    for sz in ("50x50", "100x100"):
        for p in P_VALS:
            sub = [r for r in raw if r["Size"] == sz and abs(r["p"] - p) < 1e-9]
            sum_rows.append(
                {
                    "Size": sz,
                    "p": p,
                    "p_pct": int(round(p * 100)),
                    "N_imgs": len(sub),
                    "H_cells_Mean": round(float(np.mean([r["H_cells"] for r in sub])), 1),
                    "All_Feasible": all(r["All_Feasible"] for r in sub),
                    "Conflict_Count": sum(1 for r in sub if r["conflict_real"]),
                    "r_cov_on_ben_Mean": round(float(np.mean([r["r_cov_on_ben"] for r in sub])), 4),
                    "r_ben_on_cov_Mean": round(float(np.mean([r["r_ben_on_cov"] for r in sub])), 4),
                    "SVReC_HV_Mean": round(float(np.mean([r["SVReC_HV"] for r in sub])), 5),
                    "H-First_HV_Mean": round(float(np.mean([r["H-First_HV"] for r in sub])), 5),
                    "GA-weighted_HV_Mean": round(float(np.mean([r["GA-weighted_HV"] for r in sub])), 5),
                    "MO-ACO_HV_Mean": round(float(np.mean([r["MO-ACO_HV"] for r in sub])), 5),
                    "NSGA-II_HV_Mean": round(float(np.mean([r["NSGA-II_HV"] for r in sub])), 5),
                    "MO-ACO_IGD_Mean": round(float(np.mean([r["MO-ACO_IGD"] for r in sub])), 5),
                    "NSGA-II_IGD_Mean": round(float(np.mean([r["NSGA-II_IGD"] for r in sub])), 5),
                    "MO-ACO_front_Mean": round(float(np.mean([r["MO-ACO_front"] for r in sub])), 2),
                    "NSGA-II_front_Mean": round(float(np.mean([r["NSGA-II_front"] for r in sub])), 2),
                    "NSGA-II_fcov_pct_Mean": round(float(np.mean([r["NSGA-II_fcov_pct"] for r in sub])), 2),
                    "NSGA-II_fben_pct_Mean": round(float(np.mean([r["NSGA-II_fben_pct"] for r in sub])), 2),
                }
            )
    _write_csv(SUPP_DIR / "sensitivity_p_summary.csv", sum_rows)

    # Ve bieu do 1x3 do nhay p
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.6), dpi=160)
    x_p = [5, 10, 20]

    # Panel (a): HV theo p (100x100 vs 50x50 cho cac thuat toan chinh, ve 100x100 va 50x50 hoac ve NSGA-II / GA-weighted / MO-ACO / H-First / SVReC TB)
    ax = axes[0]
    for sz_lbl, ls, mkr in [("50×50", "-", "o"), ("100×100", "--", "s")]:
        sz_key = "50x50" if "50" in sz_lbl else "100x100"
        rows_sz = [r for r in sum_rows if r["Size"] == sz_key]
        ax.plot(x_p, [r["NSGA-II_HV_Mean"] for r in rows_sz], color="#d62728", linestyle=ls, marker=mkr, linewidth=2.0, label=f"NSGA-II ({sz_lbl})")
        ax.plot(x_p, [r["GA-weighted_HV_Mean"] for r in rows_sz], color="#1f77b4", linestyle=ls, marker=mkr, linewidth=1.6, label=f"GA-weighted ({sz_lbl})")
        ax.plot(x_p, [r["MO-ACO_HV_Mean"] for r in rows_sz], color="#2ca02c", linestyle=ls, marker=mkr, linewidth=1.6, label=f"MO-ACO ({sz_lbl})")
    ax.set_xticks(x_p)
    ax.set_xticklabels(["5%", "10%", "20%"])
    ax.set_xlabel("Ngưỡng tập rủi ro cao $p$")
    ax.set_ylabel("Hypervolume (HV)")
    ax.set_title("(a) Chất lượng Hypervolume theo $p$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.6, ncol=1, loc="best")

    # Panel (b): Ty so danh gia cheo r_cov->ben va r_ben->cov so voi nguong 95%
    ax = axes[1]
    for sz_lbl, col_a, col_b, mkr in [
        ("50×50", "#1f77b4", "#ff7f0e", "o"),
        ("100×100", "#9467bd", "#d62728", "s"),
    ]:
        sz_key = "50x50" if "50" in sz_lbl else "100x100"
        rows_sz = [r for r in sum_rows if r["Size"] == sz_key]
        ax.plot(
            x_p,
            [r["r_cov_on_ben_Mean"] * 100.0 for r in rows_sz],
            color=col_a,
            marker=mkr,
            linestyle="-",
            linewidth=1.9,
            label=f"$r_{{cov\\to ben}}$ ({sz_lbl})",
        )
        ax.plot(
            x_p,
            [r["r_ben_on_cov_Mean"] * 100.0 for r in rows_sz],
            color=col_b,
            marker=mkr,
            linestyle="--",
            linewidth=1.9,
            label=f"$r_{{ben\\to cov}}$ ({sz_lbl})",
        )
    ax.axhline(95.0, color="black", linestyle=":", linewidth=1.5, label="Ngưỡng 95% (xung đột <95%)")
    ax.set_xticks(x_p)
    ax.set_xticklabels(["5%", "10%", "20%"])
    ax.set_ylim(55.0, 102.0)
    ax.set_xlabel("Ngưỡng tập rủi ro cao $p$")
    ax.set_ylabel("Tỷ lệ đạt chéo (%)")
    ax.set_title("(b) Xung đột mục tiêu qua đánh giá chéo")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.6, loc="lower right")

    # Panel (c): Kich thuoc mat tran Pareto theo p
    ax = axes[2]
    width = 1.6
    r50 = [r for r in sum_rows if r["Size"] == "50x50"]
    r100 = [r for r in sum_rows if r["Size"] == "100x100"]
    ax.plot(x_p, [r["NSGA-II_front_Mean"] for r in r50], color="#d62728", marker="o", linestyle="-", linewidth=2.0, label="NSGA-II (50×50)")
    ax.plot(x_p, [r["NSGA-II_front_Mean"] for r in r100], color="#d62728", marker="s", linestyle="--", linewidth=2.0, label="NSGA-II (100×100)")
    ax.plot(x_p, [r["MO-ACO_front_Mean"] for r in r50], color="#2ca02c", marker="o", linestyle="-", linewidth=1.7, label="MO-ACO (50×50)")
    ax.plot(x_p, [r["MO-ACO_front_Mean"] for r in r100], color="#2ca02c", marker="s", linestyle="--", linewidth=1.7, label="MO-ACO (100×100)")
    ax.set_xticks(x_p)
    ax.set_xticklabels(["5%", "10%", "20%"])
    ax.set_xlabel("Ngưỡng tập rủi ro cao $p$")
    ax.set_ylabel("Số nghiệm không bị chi phối TB")
    ax.set_title("(c) Độ phong phú mặt trận Pareto theo $p$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0, loc="best")

    fig.suptitle(
        "Phân tích xung đột mục tiêu & độ nhạy theo ngưỡng tập rủi ro cao $p \\in \\{5\\%, 10\\%, 20\\%\\}$ (TB 6 ảnh test)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    p_fig = FIG_DIR / "sensitivity_p_chart.png"
    fig.savefig(p_fig, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved S2 summary & plot: {p_fig}", flush=True)


def _run_s3(tuned: dict[str, dict]) -> None:
    print("\n=== Running S3: RescueNet 10778 Case Study ===", flush=True)
    inst = _load_instance("50x50", "bmedium", "10778")
    H = high_risk_mask(inst, p=0.10)
    seeds = [
        svrec(inst).routes,
        na_greedy(inst).routes,
        heu_greedy(inst).routes,
        h_first(inst, H).routes,
    ]

    baselines: dict[str, dict] = {}
    for gname, fn in [("Zig-Zag", zigzag), ("Na-Greedy", na_greedy), ("Heu-Greedy", heu_greedy), ("SVReC", svrec)]:
        ev = evaluate(inst, fn(inst).routes, H)
        baselines[gname] = {
            "fcov_pct": round(float(ev["f_cov_norm"]) * 100.0, 3),
            "fben_pct": round(float(ev["f_ben_norm"]) * 100.0, 3),
            "H_covered": int(ev["H_covered"]),
            "HV": round(float(hypervolume_2d(np.array([ev["objs"]]))), 5),
            "feasible": bool(ev["feasible"]),
        }
    ev_hf = evaluate(inst, h_first(inst, H).routes, H)
    baselines["H-First"] = {
        "fcov_pct": round(float(ev_hf["f_cov_norm"]) * 100.0, 3),
        "fben_pct": round(float(ev_hf["f_ben_norm"]) * 100.0, 3),
        "H_covered": int(ev_hf["H_covered"]),
        "HV": round(float(hypervolume_2d(np.array([ev_hf["objs"]]))), 5),
        "feasible": bool(ev_hf["feasible"]),
    }

    p_aco, p_ga, p_gw, p_ma, p_ns = tuned["ACO"], tuned["GA"], tuned["GA-weighted"], tuned["MO-ACO"], tuned["NSGA-II"]
    sol_aco = aco(inst, G=1000, A=int(p_aco["A"]), q0=float(p_aco["q0"]), alpha=float(p_aco["alpha"]), beta=float(p_aco["beta"]), rho=float(p_aco["rho"]), eps_decay=float(p_aco["eps_decay"]), seed=42, max_evals=600)
    ev_aco = evaluate(inst, sol_aco.routes, H)
    baselines["ACO"] = {
        "fcov_pct": round(float(ev_aco["f_cov_norm"]) * 100.0, 3),
        "fben_pct": round(float(ev_aco["f_ben_norm"]) * 100.0, 3),
        "H_covered": int(ev_aco["H_covered"]),
        "HV": round(float(hypervolume_2d(np.array([ev_aco["objs"]]))), 5),
        "feasible": bool(ev_aco["feasible"]),
    }

    sol_ga = ga(inst, pop_size=int(p_ga["pop_size"]), n_generations=1000, crossover_prob=float(p_ga["crossover_prob"]), mutation_prob=float(p_ga["mutation_prob"]), seed=42, max_evals=600)
    ev_ga = evaluate(inst, sol_ga.routes, H)
    baselines["GA"] = {
        "fcov_pct": round(float(ev_ga["f_cov_norm"]) * 100.0, 3),
        "fben_pct": round(float(ev_ga["f_ben_norm"]) * 100.0, 3),
        "H_covered": int(ev_ga["H_covered"]),
        "HV": round(float(hypervolume_2d(np.array([ev_ga["objs"]]))), 5),
        "feasible": bool(ev_ga["feasible"]),
    }

    ind_gw = ga_scalar(inst, H, 0.5, 0.5, pop_size=int(p_gw["pop_size"]), n_generations=1000, crossover_prob=float(p_gw["crossover_prob"]), mutation_prob=float(p_gw["mutation_prob"]), block_xover=bool(p_gw["block_xover"]), corridor_mut=bool(p_gw["corridor_mut"]), seed=42, seeds=seeds, max_evals=600)
    ev_gw = evaluate(inst, ind_gw.routes, H)
    baselines["GA-weighted"] = {
        "fcov_pct": round(float(ev_gw["f_cov_norm"]) * 100.0, 3),
        "fben_pct": round(float(ev_gw["f_ben_norm"]) * 100.0, 3),
        "H_covered": int(ev_gw["H_covered"]),
        "HV": round(float(hypervolume_2d(np.array([ev_gw["objs"]]))), 5),
        "feasible": bool(ev_gw["feasible"]),
    }

    arch_ma, _ = mo_aco(inst, H, G=1000, A=int(p_ma["A"]), q0=float(p_ma["q0"]), alpha=float(p_ma["alpha"]), beta=float(p_ma["beta"]), rho=float(p_ma["rho"]), eps_decay=float(p_ma["eps_decay"]), nb=int(p_ma["nb"]), seed=42, seeds=seeds, max_evals=600)
    arch_ns, _ = nsga2(inst, H, pop_size=int(p_ns["pop_size"]), n_generations=1000, crossover_prob=float(p_ns["crossover_prob"]), mutation_prob=float(p_ns["mutation_prob"]), block_xover=bool(p_ns["block_xover"]), corridor_mut=bool(p_ns["corridor_mut"]), seed=42, seeds=seeds, max_evals=600)

    ns_items = sorted(arch_ns.items, key=lambda it: it[0][0])
    sol_B_objs, sol_B_routes = max(ns_items, key=lambda it: (it[0][1], it[0][0]))
    sol_A_objs, sol_A_routes = max(ns_items, key=lambda it: (it[0][0], it[0][1]))
    # Knee: diem cuc dai tong chuan hoa trong tap Pareto (hoac khoang cach toi diem toi thieu)
    cov_arr = np.array([it[0][0] for it in ns_items])
    ben_arr = np.array([it[0][1] for it in ns_items])
    cov_n = (cov_arr - cov_arr.min()) / max(cov_arr.max() - cov_arr.min(), 1e-9)
    ben_n = (ben_arr - ben_arr.min()) / max(ben_arr.max() - ben_arr.min(), 1e-9)
    knee_idx = int(np.argmax(cov_n + ben_n))
    sol_C_objs, sol_C_routes = ns_items[knee_idx]

    def _sol_detail(routes):
        ev = evaluate(inst, routes, H)
        per_uav = []
        for k, r in enumerate(routes):
            T_k, E_k = route_metrics(inst, k, r)
            cap_k = inst.eta * inst.uavs[k].B
            per_uav.append(
                {
                    "uav": k,
                    "depot": list(inst.uavs[k].depot),
                    "cells": len(r),
                    "H_in_route": sum(1 for c in r if H[c]),
                    "time_s": round(T_k, 2),
                    "D": round(inst.D, 2),
                    "energy": round(E_k, 2),
                    "battery_cap": round(cap_k, 2),
                    "battery_pct": round(100.0 * E_k / cap_k, 1) if cap_k > 0 else 0.0,
                }
            )
        return {
            "fcov": round(float(ev["f_cov"]), 3),
            "fcov_pct": round(float(ev["f_cov_norm"]) * 100.0, 3),
            "fben": round(float(ev["f_ben"]), 3),
            "fben_pct": round(float(ev["f_ben_norm"]) * 100.0, 3),
            "H_covered": int(ev["H_covered"]),
            "total_cells": int(ev["cells"]),
            "feasible": bool(ev["feasible"]),
            "per_uav": per_uav,
        }

    case_info = {
        "img_id": "10778",
        "config": "50x50_bmedium",
        "K": inst.K,
        "D": round(inst.D, 2),
        "Total_W": round(float(inst.w.sum()), 3),
        "Total_WH": round(float(inst.w[H].sum()), 3),
        "H_cells": int(H.sum()),
        "max_evals": 600,
        "baselines": baselines,
        "MO-ACO_HV": round(float(hypervolume_2d(arch_ma.points())), 5),
        "MO-ACO_front_size": len(arch_ma.items),
        "NSGA-II_HV": round(float(hypervolume_2d(arch_ns.points())), 5),
        "NSGA-II_front_size": len(ns_items),
        "Solution_A_max_fcov": _sol_detail(sol_A_routes),
        "Solution_B_max_fben": _sol_detail(sol_B_routes),
        "Solution_C_knee": _sol_detail(sol_C_routes),
    }
    (SUPP_DIR / "case_study_10778.json").write_text(
        json.dumps(case_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Ve hinh 1x3: (a) Pareto front, (b) Lo trinh nghiem A, (c) Lo trinh nghiem B
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.0), dpi=160)

    # Panel (a)
    ax = axes[0]
    ma_pts = arch_ma.points() * 100.0
    ma_pts = ma_pts[np.argsort(ma_pts[:, 0])]
    ns_pts = arch_ns.points() * 100.0
    ns_pts = ns_pts[np.argsort(ns_pts[:, 0])]

    ax.plot(ns_pts[:, 0], ns_pts[:, 1], "-o", color="#d62728", markersize=5.5, linewidth=2.0, label=f"NSGA-II ({len(ns_pts)} điểm)", zorder=4)
    ax.plot(ma_pts[:, 0], ma_pts[:, 1], "--s", color="#2ca02c", markersize=5.0, linewidth=1.6, label=f"MO-ACO ({len(ma_pts)} điểm)", zorder=3)

    single_markers = [
        ("SVReC", "P", "#444444", (-38, -16)),
        ("H-First", "^", "#8c564b", (6, -12)),
        ("GA", "D", "#ff7f0e", (8, -4)),
        ("GA-weighted", "*", "#1f77b4", (-58, -18)),
        ("ACO", "v", "#9467bd", (8, -3)),
    ]
    for bname, mk, col, ofs in single_markers:
        bx, by = baselines[bname]["fcov_pct"], baselines[bname]["fben_pct"]
        ms = 11 if mk == "*" else 7.5
        ax.plot(bx, by, marker=mk, color=col, markersize=ms, linestyle="None", label=bname, zorder=4)
        ax.annotate(bname, (bx, by), xytext=ofs, textcoords="offset points", fontsize=7.8, color=col, fontweight="bold")

    # Danh dau A, B, C
    for lbl, objs, ofs in [
        ("B (max $f_{ben}$)", sol_B_objs, (16, 12)),
        ("C (cân bằng)", sol_C_objs, (-64, 20)),
        ("A (max $f_{cov}$)", sol_A_objs, (-68, -24)),
    ]:
        px, py = objs[0] * 100.0, objs[1] * 100.0
        ax.scatter([px], [py], s=110, facecolors="none", edgecolors="black", linewidths=1.8, zorder=6)
        ax.annotate(
            lbl,
            (px, py),
            xytext=ofs,
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="black", alpha=0.9),
            arrowprops=dict(arrowstyle="->", lw=0.9, color="black"),
            zorder=7,
        )

    ax.set_xlim(18.1, 25.3)
    ax.set_ylim(5.5, 26.8)
    ax.set_xlabel("Độ phủ rủi ro tổng $f_{\\mathrm{cov}}$ (%)", fontsize=9.5)
    ax.set_ylabel("Lợi ích tiếp cận sớm $f_{\\mathrm{ben}}$ (%)", fontsize=9.5)
    ax.set_title("(a) Mặt trận Pareto & các baseline", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.6, loc="upper right", frameon=True, framealpha=0.95)

    # Panel (b) va (c): Ban do rui ro + lo trinh 6 UAV
    uav_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#008b8b"]
    hi, hj = np.where(H)

    for ax_p, sol_routes, title_str in [
        (
            axes[1],
            sol_A_routes,
            f"(b) Nghiệm A (max $f_{{cov}}$): {sol_A_objs[0]*100:.1f}% cov, {sol_A_objs[1]*100:.1f}% ben",
        ),
        (
            axes[2],
            sol_B_routes,
            f"(c) Nghiệm B (max $f_{{ben}}$): {sol_B_objs[0]*100:.1f}% cov, {sol_B_objs[1]*100:.1f}% ben",
        ),
    ]:
        ax_p.imshow(inst.w, cmap="YlOrRd", vmin=0.0, vmax=max(float(inst.w.max()), 1e-6), origin="upper", alpha=0.78)
        # Vien nhe cac o H
        ax_p.scatter(hj, hi, s=6, marker="s", facecolors="none", edgecolors="#660000", linewidths=0.4, alpha=0.45, label="Vùng $H$ (top 10%)")
        for k, r in enumerate(sol_routes):
            dep = inst.uavs[k].depot
            xs = [dep[1]] + [c[1] for c in r] + [dep[1]]
            ys = [dep[0]] + [c[0] for c in r] + [dep[0]]
            ax_p.plot(xs, ys, color=uav_colors[k], linewidth=1.6, alpha=0.92, label=f"UAV {k+1} ({len(r)} ô)")
            ax_p.scatter([dep[1]], [dep[0]], marker="*", s=110, color=uav_colors[k], edgecolors="black", linewidths=0.7, zorder=6)
        ax_p.set_title(title_str, fontsize=10.2, fontweight="bold")
        ax_p.set_xlabel("Cột lưới $j$")
        ax_p.set_ylabel("Hàng lưới $i$")
        ax_p.legend(fontsize=7.0, loc="upper right", ncol=2, frameon=True, framealpha=0.9)

    fig.suptitle(
        "Nghiên cứu tình huống trên ảnh RescueNet #10778 (50×50, $K=6$, bmedium, $p=10\\%$, max_evals = 600)",
        fontsize=11.8,
        fontweight="bold",
    )
    fig.tight_layout()
    p_fig = FIG_DIR / "case_study_rescuenet_10778.png"
    fig.savefig(p_fig, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved S3 case study & plot: {p_fig}", flush=True)


def main() -> None:
    SUPP_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    tuned = _load_tuned_params()
    t0 = time.perf_counter()
    if "--s3-only" in sys.argv:
        _run_s3(tuned)
    else:
        _run_s1(tuned)
        _run_s2(tuned)
        _run_s3(tuned)
    print(f"\nALL SUPPLEMENTARY EXPERIMENTS FINISHED in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
