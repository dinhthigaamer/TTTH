"""analyze_eval_logs.py - Phan tich va ve bieu do hoi tu tuc thi tu cac file .jsonl
duoc ghi boi eval_logged.py (cat bang o moi moc thoi gian va NFE bat ky).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from common import hypervolume_2d, igd, pareto_filter

BUDGETS_ALL = ["blow", "bmedium", "bhigh"]
CONFIG_ORDER = [
    "50x50_blow",
    "50x50_bmedium",
    "50x50_bhigh",
    "100x100_blow",
    "100x100_bmedium",
    "100x100_bhigh",
]
GREEDY_NAMES = ["Zig-Zag", "Na-Greedy", "Heu-Greedy", "SVReC", "H-First"]
META_ALGOS = ["ACO", "GA", "GA-weighted", "MO-ACO", "NSGA-II"]
ALL_DISPLAY_ORDER = GREEDY_NAMES[:4] + ["ACO", "GA", "H-First", "GA-weighted", "MO-ACO", "NSGA-II"]


def _load_jsonl_map(path: Path) -> dict[tuple[str, str], dict]:
    mp: dict[tuple[str, str], dict] = {}
    if not path.exists():
        return mp
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            k = (str(rec["Config"]), str(rec["img_id"]))
            mp[k] = rec
    return mp


def _entry_at_cutoff(trace: list, limit: float, mode: str) -> tuple[np.ndarray, int]:
    if not trace:
        return np.zeros((0, 2), dtype=float), 0
    idx = 0 if mode == "time" else 1
    chosen = trace[0]
    for entry in trace:
        if float(entry[idx]) <= limit + 1e-12:
            chosen = entry
        else:
            break
    pts = np.asarray(chosen[2], dtype=float)
    if pts.ndim != 2 or pts.shape[0] == 0:
        pts = np.zeros((0, 2), dtype=float)
    return pts, int(chosen[1])


def _safe_wilcoxon(a: list[float], b: list[float]) -> str:
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    if len(arr_a) < 2 or len(arr_a) != len(arr_b) or np.allclose(arr_a, arr_b):
        return "1.0"
    try:
        return f"{wilcoxon(arr_a, arr_b).pvalue:.2e}"
    except ValueError:
        return "1.0"


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _compute_snapshot(
    greedy_map: dict[tuple[str, str], dict],
    meta_maps: dict[str, dict[tuple[str, str], dict]],
    keys_by_cfg: dict[str, list[tuple[str, str]]],
    limit: float,
    mode: str,
) -> tuple[list[dict], dict[str, dict]]:
    """Tra ve (summary_rows theo Config, overall_metrics[scope][algo])."""
    avail_metas = [a for a in META_ALGOS if a in meta_maps and meta_maps[a]]
    avail_all = (
        [a for a in ALL_DISPLAY_ORDER if a in GREEDY_NAMES and greedy_map]
        if greedy_map
        else []
    )
    ordered_algos = [
        a for a in ALL_DISPLAY_ORDER if (a in GREEDY_NAMES and greedy_map) or (a in avail_metas)
    ]

    summary_rows: list[dict] = []
    # De tinh overall mean tren tung scope
    per_inst_store: list[tuple[str, str, dict[str, dict]]] = []

    for cfg in CONFIG_ORDER:
        keys = keys_by_cfg.get(cfg, [])
        if not keys:
            continue
        sz = cfg.split("_", 1)[0]

        # Lay reference dict tu greedy hoac meta dau tien
        ref_source = greedy_map if greedy_map else meta_maps[avail_metas[0]]
        total_w_arr = [float(ref_source[k]["Total_W"]) for k in keys]
        total_wh_arr = [float(ref_source[k]["Total_WH"]) for k in keys]

        inst_algo_metrics: list[dict[str, dict]] = []
        all_feasible = True

        for k in keys:
            tw = float(ref_source[k]["Total_W"])
            twh = float(ref_source[k]["Total_WH"])
            pts_per_algo: dict[str, np.ndarray] = {}
            metrics_k: dict[str, dict] = {}

            if greedy_map and k in greedy_map:
                gres = greedy_map[k]["results"]
                for gname in GREEDY_NAMES:
                    g = gres[gname]
                    pts = np.asarray(g["pts"], dtype=float)
                    pts_per_algo[gname] = pts
                    feas = bool(g["feasible"])
                    all_feasible = all_feasible and feas
                    metrics_k[gname] = {
                        "fcov": float(g["fcov"]),
                        "fcov_pct": float(g["fcov_norm"]) * 100.0,
                        "fben": float(g["fben"]),
                        "fben_pct": float(g["fben_norm"]) * 100.0,
                        "HV": float(hypervolume_2d(pts)),
                        "front": 1,
                        "evals": 1,
                        "feasible": feas,
                    }

            for a in avail_metas:
                rec = meta_maps[a][k]
                pts, ev_cnt = _entry_at_cutoff(rec["trace"], limit, mode)
                pts_per_algo[a] = pts
                feas = bool(rec.get("feasible", True))
                all_feasible = all_feasible and feas
                if len(pts) > 0:
                    fc_norm = float(np.max(pts[:, 0]))
                    fb_norm = float(np.max(pts[:, 1]))
                    front_n = int(len(pareto_filter(pts)))
                    hv = float(hypervolume_2d(pts))
                else:
                    fc_norm, fb_norm, front_n, hv = 0.0, 0.0, 0, 0.0
                metrics_k[a] = {
                    "fcov": fc_norm * tw,
                    "fcov_pct": fc_norm * 100.0,
                    "fben": fb_norm * twh,
                    "fben_pct": fb_norm * 100.0,
                    "HV": hv,
                    "front": front_n,
                    "evals": ev_cnt,
                    "feasible": feas,
                }

            non_empty = [p for p in pts_per_algo.values() if len(p) > 0]
            ref_front = pareto_filter(np.vstack(non_empty)) if non_empty else np.zeros((0, 2))
            for a_name, pts_a in pts_per_algo.items():
                pf_a = pareto_filter(pts_a) if len(pts_a) > 0 else np.zeros((0, 2))
                metrics_k[a_name]["IGD"] = float(igd(pf_a, ref_front)) if len(ref_front) > 0 else 0.0

            inst_algo_metrics.append(metrics_k)
            per_inst_store.append((cfg, sz, metrics_k))

        srow: dict = {
            "Config": cfg,
            "Slice_Mode": mode,
            "Cutoff": limit,
            "N_imgs": len(keys),
            "Mean_Total_W": round(float(np.mean(total_w_arr)), 2),
            "Mean_Total_WH": round(float(np.mean(total_wh_arr)), 2),
            "All_Feasible": all_feasible,
        }
        for a in ordered_algos:
            srow[f"{a}_fcov_mean"] = round(float(np.mean([m[a]["fcov"] for m in inst_algo_metrics])), 2)
            srow[f"{a}_fcov_pct_mean"] = round(float(np.mean([m[a]["fcov_pct"] for m in inst_algo_metrics])), 2)
            srow[f"{a}_fben_mean"] = round(float(np.mean([m[a]["fben"] for m in inst_algo_metrics])), 2)
            srow[f"{a}_fben_pct_mean"] = round(float(np.mean([m[a]["fben_pct"] for m in inst_algo_metrics])), 2)
            srow[f"{a}_HV_mean"] = round(float(np.mean([m[a]["HV"] for m in inst_algo_metrics])), 5)
            srow[f"{a}_IGD_mean"] = round(float(np.mean([m[a]["IGD"] for m in inst_algo_metrics])), 5)
            srow[f"{a}_front_mean"] = round(float(np.mean([m[a]["front"] for m in inst_algo_metrics])), 2)
            if a in avail_metas:
                srow[f"{a}_evals_mean"] = round(float(np.mean([m[a]["evals"] for m in inst_algo_metrics])), 1)

        if "NSGA-II" in avail_metas and "GA" in avail_metas:
            srow["p_NSGA2_vs_GA_fcov"] = _safe_wilcoxon(
                [m["NSGA-II"]["fcov"] for m in inst_algo_metrics],
                [m["GA"]["fcov"] for m in inst_algo_metrics],
            )
            srow["p_NSGA2_vs_GA_HV"] = _safe_wilcoxon(
                [m["NSGA-II"]["HV"] for m in inst_algo_metrics],
                [m["GA"]["HV"] for m in inst_algo_metrics],
            )
        if "NSGA-II" in avail_metas and "GA-weighted" in avail_metas:
            srow["p_NSGA2_vs_GAw_HV"] = _safe_wilcoxon(
                [m["NSGA-II"]["HV"] for m in inst_algo_metrics],
                [m["GA-weighted"]["HV"] for m in inst_algo_metrics],
            )
        if "NSGA-II" in avail_metas and "MO-ACO" in avail_metas:
            srow["p_NSGA2_vs_MOACO_HV"] = _safe_wilcoxon(
                [m["NSGA-II"]["HV"] for m in inst_algo_metrics],
                [m["MO-ACO"]["HV"] for m in inst_algo_metrics],
            )
        if "MO-ACO" in avail_metas and "ACO" in avail_metas:
            srow["p_MOACO_vs_ACO_fcov"] = _safe_wilcoxon(
                [m["MO-ACO"]["fcov"] for m in inst_algo_metrics],
                [m["ACO"]["fcov"] for m in inst_algo_metrics],
            )

        summary_rows.append(srow)

    overall: dict[str, dict] = {}
    for scope in ("All", "50x50", "100x100"):
        sub = [
            m for (_, sz, m) in per_inst_store if scope == "All" or sz == scope
        ]
        if not sub:
            continue
        overall[scope] = {}
        for a in ordered_algos:
            overall[scope][a] = {
                "N_Instances": len(sub),
                "fcov_pct_Mean": round(float(np.mean([m[a]["fcov_pct"] for m in sub])), 3),
                "fben_pct_Mean": round(float(np.mean([m[a]["fben_pct"] for m in sub])), 3),
                "HV_Mean": round(float(np.mean([m[a]["HV"] for m in sub])), 6),
                "IGD_Mean": round(float(np.mean([m[a]["IGD"] for m in sub])), 6),
                "front_Mean": round(float(np.mean([m[a]["front"] for m in sub])), 2),
                "evals_Mean": round(float(np.mean([m[a]["evals"] for m in sub])), 1),
            }
    return summary_rows, overall


def _plot_curves(
    out_dir: Path,
    greedy_map: dict[tuple[str, str], dict],
    meta_maps: dict[str, dict[tuple[str, str], dict]],
    keys_by_cfg: dict[str, list[tuple[str, str]]],
    at_times: list[float],
    eval_horizon: int | None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    avail_metas = [a for a in META_ALGOS if a in meta_maps and meta_maps[a]]
    if not avail_metas:
        return

    colors = {
        "NSGA-II": "#d62728",
        "GA-weighted": "#1f77b4",
        "MO-ACO": "#2ca02c",
        "GA": "#ff7f0e",
        "ACO": "#9467bd",
    }
    lstyles = {
        "NSGA-II": "-",
        "GA-weighted": "--",
        "MO-ACO": "-.",
        "GA": ":",
        "ACO": (0, (3, 1, 1, 1)),
    }

    for sz in ("50x50", "100x100"):
        sz_keys = [k for cfg in CONFIG_ORDER if cfg.startswith(sz + "_") for k in keys_by_cfg.get(cfg, [])]
        if not sz_keys:
            continue
        sz_cfgs = sorted({k[0] for k in sz_keys})
        if len(sz_cfgs) == 1:
            scope_lbl = f"TB {len(sz_keys)} ảnh — {sz_cfgs[0]}"
        else:
            scope_lbl = f"TB {len(sz_keys)} instances ({len(sz_keys)//len(sz_cfgs)} ảnh × {len(sz_cfgs)} budget)"

        # --- 1. Bieu do hoi tu theo Thoi gian (giay) ---
        end_times = [
            float(meta_maps[a][k]["time_s"]) for a in avail_metas for k in sz_keys
        ]
        max_t = float(max(at_times)) if at_times else float(np.median(end_times))
        max_obs_med = float(np.median(end_times))
        if max_obs_med > 0 and max_t > max_obs_med * 1.15:
            max_t = max_obs_med
        t_grid = np.linspace(0.0, max_t, 61)

        fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=150)
        for a in ["NSGA-II", "GA-weighted", "MO-ACO", "GA", "ACO"]:
            if a not in avail_metas:
                continue
            hv_curve = []
            fcov_curve = []
            for tq in t_grid:
                hvs = []
                fcs = []
                for k in sz_keys:
                    pts, _ = _entry_at_cutoff(meta_maps[a][k]["trace"], float(tq), "time")
                    if len(pts) > 0:
                        hvs.append(float(hypervolume_2d(pts)))
                        fcs.append(float(np.max(pts[:, 0])) * 100.0)
                    else:
                        hvs.append(0.0)
                        fcs.append(0.0)
                hv_curve.append(float(np.mean(hvs)))
                fcov_curve.append(float(np.mean(fcs)))
            axes[0].plot(
                t_grid, hv_curve, label=a, color=colors[a], linestyle=lstyles[a], linewidth=2.1
            )
            axes[1].plot(
                t_grid, fcov_curve, label=a, color=colors[a], linestyle=lstyles[a], linewidth=2.1
            )

        if greedy_map:
            for gname, gcol in [("SVReC", "#555555"), ("H-First", "#8c564b")]:
                ghvs = [
                    float(hypervolume_2d(np.asarray(greedy_map[k]["results"][gname]["pts"], dtype=float)))
                    for k in sz_keys
                    if k in greedy_map
                ]
                gfcs = [
                    float(greedy_map[k]["results"][gname]["fcov_norm"]) * 100.0
                    for k in sz_keys
                    if k in greedy_map
                ]
                if ghvs:
                    axes[0].axhline(float(np.mean(ghvs)), color=gcol, linestyle=":", linewidth=1.3, label=f"{gname} (greedy)")
                    axes[1].axhline(float(np.mean(gfcs)), color=gcol, linestyle=":", linewidth=1.3, label=f"{gname} (greedy)")

        axes[0].set_title(f"Hội tụ Hypervolume theo thời gian ({sz})")
        axes[0].set_xlabel("Thời gian chạy (giây)")
        axes[0].set_ylabel("Hypervolume (HV)")
        axes[0].grid(True, alpha=0.3)

        axes[1].set_title(f"Hội tụ Coverage tốt nhất theo thời gian ({sz})")
        axes[1].set_xlabel("Thời gian chạy (giây)")
        axes[1].set_ylabel("Coverage tốt nhất $f_{cov}$ (%)")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc="lower right", fontsize=8.5, frameon=True)

        fig.suptitle(
            f"Đường hội tụ theo Thời gian — RescueNet {sz} ({scope_lbl})",
            fontsize=11.5,
            fontweight="bold",
        )
        fig.tight_layout()
        p_time = out_dir / f"convergence_time_{sz}.png"
        fig.savefig(p_time, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved plot: {p_time}", flush=True)

        # --- 2. Bieu do hoi tu theo Tong loi goi danh gia (NFE) ---
        med_evals_by_algo = [
            float(np.median([meta_maps[a][k]["total_evals"] for k in sz_keys]))
            for a in avail_metas
        ]
        max_nfe = int(eval_horizon) if eval_horizon is not None else max(1, int(min(med_evals_by_algo)))
        n_pts = min(max_nfe, 80)
        e_grid = np.unique(np.round(np.linspace(1, max_nfe, max(2, n_pts))).astype(int))

        fig2, axes2 = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=150)
        for a in ["NSGA-II", "GA-weighted", "MO-ACO", "GA", "ACO"]:
            if a not in avail_metas:
                continue
            hv_curve = []
            fcov_curve = []
            for eq in e_grid:
                hvs = []
                fcs = []
                for k in sz_keys:
                    pts, _ = _entry_at_cutoff(meta_maps[a][k]["trace"], float(eq), "evals")
                    if len(pts) > 0:
                        hvs.append(float(hypervolume_2d(pts)))
                        fcs.append(float(np.max(pts[:, 0])) * 100.0)
                    else:
                        hvs.append(0.0)
                        fcs.append(0.0)
                hv_curve.append(float(np.mean(hvs)))
                fcov_curve.append(float(np.mean(fcs)))
            axes2[0].plot(
                e_grid, hv_curve, label=a, color=colors[a], linestyle=lstyles[a], linewidth=2.1
            )
            axes2[1].plot(
                e_grid, fcov_curve, label=a, color=colors[a], linestyle=lstyles[a], linewidth=2.1
            )

        if greedy_map:
            for gname, gcol in [("SVReC", "#555555"), ("H-First", "#8c564b")]:
                ghvs = [
                    float(hypervolume_2d(np.asarray(greedy_map[k]["results"][gname]["pts"], dtype=float)))
                    for k in sz_keys
                    if k in greedy_map
                ]
                gfcs = [
                    float(greedy_map[k]["results"][gname]["fcov_norm"]) * 100.0
                    for k in sz_keys
                    if k in greedy_map
                ]
                if ghvs:
                    axes2[0].axhline(float(np.mean(ghvs)), color=gcol, linestyle=":", linewidth=1.3, label=f"{gname} (greedy)")
                    axes2[1].axhline(float(np.mean(gfcs)), color=gcol, linestyle=":", linewidth=1.3, label=f"{gname} (greedy)")

        axes2[0].set_title(f"Hội tụ Hypervolume theo số lời gọi đánh giá ({sz})")
        axes2[0].set_xlabel("Tổng lời gọi đánh giá (NFE)")
        axes2[0].set_ylabel("Hypervolume (HV)")
        axes2[0].grid(True, alpha=0.3)

        axes2[1].set_title(f"Hội tụ Coverage tốt nhất theo số lời gọi đánh giá ({sz})")
        axes2[1].set_xlabel("Tổng lời gọi đánh giá (NFE)")
        axes2[1].set_ylabel("Coverage tốt nhất $f_{cov}$ (%)")
        axes2[1].grid(True, alpha=0.3)
        axes2[1].legend(loc="lower right", fontsize=8.5, frameon=True)

        fig2.suptitle(
            f"Đường hội tụ theo Tổng lời gọi đánh giá (1 → {max_nfe} NFE) — RescueNet {sz}",
            fontsize=11.5,
            fontweight="bold",
        )
        fig2.tight_layout()
        p_evals = out_dir / f"convergence_evals_{sz}.png"
        fig2.savefig(p_evals, bbox_inches="tight")
        plt.close(fig2)
        print(f"Saved plot: {p_evals}", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phan tich & ve bieu do tu log .jsonl")
    ap.add_argument("--log-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--at-times", nargs="+", type=float, default=[5, 10, 15, 30, 60, 90, 120])
    ap.add_argument("--at-evals", nargs="+", type=int, default=[50, 100, 200, 400])
    ap.add_argument("--eval-horizon", type=int, default=None)
    ap.add_argument("--plot", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    log_dir = Path(args.log_dir)
    if not log_dir.is_absolute():
        log_dir = CODE_DIR / log_dir
    out_dir = Path(args.out_dir) if args.out_dir else (log_dir / "analysis")
    if not out_dir.is_absolute():
        out_dir = CODE_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    greedy_map = _load_jsonl_map(log_dir / "greedy.jsonl")
    meta_maps: dict[str, dict[tuple[str, str], dict]] = {}
    for a in META_ALGOS:
        mp = _load_jsonl_map(log_dir / f"{a}.jsonl")
        if mp:
            meta_maps[a] = mp

    key_sets = []
    if greedy_map:
        key_sets.append(set(greedy_map.keys()))
    for mp in meta_maps.values():
        key_sets.append(set(mp.keys()))
    if not key_sets:
        raise FileNotFoundError(f"Khong tim thay file .jsonl nao trong {log_dir}")

    common_keys = set.intersection(*key_sets)
    if not common_keys:
        raise RuntimeError("Cac file .jsonl khong co instance chung nao!")

    keys_by_cfg: dict[str, list[tuple[str, str]]] = {}
    for k in sorted(common_keys, key=lambda x: (x[0], int(x[1]))):
        keys_by_cfg.setdefault(k[0], []).append(k)

    print(
        f"Loaded {len(common_keys)} common instances | greedy={'yes' if greedy_map else 'no'} | meta={list(meta_maps.keys())}",
        flush=True,
    )

    overall_rows: list[dict] = []
    for t_cut in args.at_times:
        srows, overall = _compute_snapshot(greedy_map, meta_maps, keys_by_cfg, t_cut, "time")
        t_lbl = f"{t_cut:g}".replace(".", "p")
        out_csv = out_dir / f"summary_time_{t_lbl}s.csv"
        _write_csv(out_csv, srows)
        print(f"Saved: {out_csv}", flush=True)
        for scope, alg_dict in overall.items():
            for a, m in alg_dict.items():
                overall_rows.append({"Scope": scope, "Time_s": t_cut, "Algo": a, **m})

    _write_csv(out_dir / "overall_vs_time.csv", overall_rows)
    print(f"Saved: {out_dir / 'overall_vs_time.csv'}", flush=True)

    for n_cut in args.at_evals:
        srows, _ = _compute_snapshot(greedy_map, meta_maps, keys_by_cfg, float(n_cut), "evals")
        out_csv = out_dir / f"summary_evals_{n_cut}.csv"
        _write_csv(out_csv, srows)
        print(f"Saved: {out_csv}", flush=True)

    if args.plot:
        _plot_curves(
            out_dir=out_dir,
            greedy_map=greedy_map,
            meta_maps=meta_maps,
            keys_by_cfg=keys_by_cfg,
            at_times=args.at_times,
            eval_horizon=args.eval_horizon,
        )


if __name__ == "__main__":
    main()
