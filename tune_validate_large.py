"""tune_validate_large.py - Kiem chung mo rong Vong 3 tren nhieu anh val RescueNet.

Danh gia Top-K + Mac dinh (tu tuning_stage2.csv) cho 5 thuat toan metaheuristic
tren 20 anh val x 6 cau hinh = 120 instances o cung ngan sach max_evals = 200.
Ho tro luu checkpoint nguyen tu theo tung instance va chong Windows Sleep.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import re
import sys
import time
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore", category=RuntimeWarning)

CODE_DIR = Path(__file__).resolve().parent
TUNE_DIR = CODE_DIR / "tuning"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from aco import aco, mo_aco
from common import Instance, UAV, evaluate, high_risk_mask, hypervolume_2d
from ga import ga, ga_scalar, nsga2
from h_first import h_first
from heu_greedy import heu_greedy
from na_greedy import na_greedy
from svrec import svrec

BUDGETS = ["blow", "bmedium", "bhigh"]
SIZES = ["50x50", "100x100"]
ALGOS = ["GA", "GA-weighted", "NSGA-II", "ACO", "MO-ACO"]

RAW_FIELDS = [
    "img_id",
    "Size",
    "Budget",
    "Config",
    "Algo",
    "Cand_ID",
    "Is_Default",
    "Metric",
    "Score",
    "HV",
    "fcov_pct",
    "fben_pct",
    "Feasible",
    "Time_s",
]


def _set_prevent_sleep(enable: bool) -> None:
    if sys.platform != "win32":
        return
    try:
        flags = 0x80000001 if enable else 0x80000000  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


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


def _load_candidates(stage2_csv: Path, top_k: int) -> list[tuple[str, int, bool, str, dict]]:
    if not stage2_csv.exists():
        raise FileNotFoundError(f"Khong tim thay {stage2_csv}")

    by_algo: dict[str, list[dict]] = {a: [] for a in ALGOS}
    with stage2_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            algo = r["Algo"]
            if algo in by_algo:
                by_algo[algo].append(r)

    cand_specs: list[tuple[str, int, bool, str, dict]] = []
    for algo in ALGOS:
        rows = by_algo[algo]
        if not rows:
            raise ValueError(f"Khong co du lieu Stage 2 cho {algo}")
        rows.sort(
            key=lambda r: (-float(r["Score_Mean"]), float(r["Time_Mean_s"]), int(r["Cand_ID"]))
        )
        chosen: list[dict] = list(rows[:top_k])
        chosen_ids = {int(r["Cand_ID"]) for r in chosen}
        if 0 not in chosen_ids:
            defaults = [r for r in rows if int(r["Cand_ID"]) == 0]
            if not defaults:
                raise ValueError(f"Khong tim thay Cand_ID=0 (mac dinh) cho {algo} trong {stage2_csv}")
            chosen.append(defaults[0])

        for r in chosen:
            cid = int(r["Cand_ID"])
            is_default = cid == 0
            metric = r["Metric"]
            params = json.loads(r["Params_JSON"])
            cand_specs.append((algo, cid, is_default, metric, params))

    return cand_specs


def _get_val_instances(
    n_imgs: int, sizes: list[str], budgets: list[str]
) -> tuple[list[str], list[tuple[str, str, str, str, str]]]:
    zips = {
        "50x50": CODE_DIR / "rescuenet_50x50.zip",
        "100x100": CODE_DIR / "rescuenet_100x100.zip",
    }

    def scan(zpath: Path) -> dict[tuple[str, str], str]:
        mp: dict[tuple[str, str], str] = {}
        with zipfile.ZipFile(zpath) as zf:
            for n in zf.namelist():
                if "/val/" in n and n.endswith("_s42.json"):
                    m = re.search(r"val/K6_(\w+)/rescuenet_(\d+)_", n)
                    if m:
                        mp[(m.group(1), m.group(2))] = n
        return mp

    maps = {sz: scan(zp) for sz, zp in zips.items()}
    common = sorted(
        set.intersection(
            *[set(img for (b, img) in maps[sz] if b == bg) for sz in SIZES for bg in BUDGETS]
        ),
        key=int,
    )
    assert len(common) >= 2 + n_imgs, (
        f"Khong du anh val chung: can {2 + n_imgs}, hien co {len(common)}"
    )
    val_imgs = common[2 : 2 + n_imgs]

    # Sap xep theo LPT (100x100 truoc, 50x50 sau; bhigh -> bmedium -> blow)
    lpt_sizes = [s for s in ["100x100", "50x50"] if s in sizes] + [
        s for s in sizes if s not in ("100x100", "50x50")
    ]
    lpt_budgets = [b for b in ["bhigh", "bmedium", "blow"] if b in budgets] + [
        b for b in budgets if b not in ("bhigh", "bmedium", "blow")
    ]

    instances: list[tuple[str, str, str, str, str]] = []
    for sz in lpt_sizes:
        zpath = str(zips[sz])
        mp = maps[sz]
        for bg in lpt_budgets:
            for img_id in val_imgs:
                instances.append((zpath, mp[(bg, img_id)], img_id, sz, bg))
    return val_imgs, instances


def _eval_instance(
    task: tuple[str, str, str, str, str, list[tuple[str, int, bool, str, dict]], int, int, float]
) -> tuple[list[dict], float]:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    zip_path, member, img_id, size, budget, cand_specs, max_evals, seed, p = task

    t_inst0 = time.perf_counter()
    with zipfile.ZipFile(zip_path) as zf:
        data = json.loads(zf.read(member))
    inst = _instance_from_dict(data)
    H = high_risk_mask(inst, p=p)
    seeds = [
        svrec(inst).routes,
        na_greedy(inst).routes,
        heu_greedy(inst).routes,
        h_first(inst, H).routes,
    ]
    cfg_name = f"{size}_{budget}"

    rows: list[dict] = []
    for algo, cid, is_default, metric, params in cand_specs:
        t0 = time.perf_counter()
        if algo == "NSGA-II":
            arch, _ = nsga2(
                inst,
                H,
                pop_size=int(params["pop_size"]),
                n_generations=1000,
                crossover_prob=float(params["crossover_prob"]),
                mutation_prob=float(params["mutation_prob"]),
                seed=seed,
                seeds=seeds,
                block_xover=bool(params["block_xover"]),
                corridor_mut=bool(params["corridor_mut"]),
                max_evals=max_evals,
            )
            dt = time.perf_counter() - t0
            evs = [evaluate(inst, r, H) for _, r in arch.items]
            feasible = bool(evs) and all(bool(e["feasible"]) for e in evs)
            hv = float(hypervolume_2d(arch.points()))
            fcov_norm = max(float(e["f_cov_norm"]) for e in evs) if evs else 0.0
            fben_norm = max(float(e["f_ben_norm"]) for e in evs) if evs else 0.0
            score = hv
        elif algo == "GA-weighted":
            ind = ga_scalar(
                inst,
                H,
                0.5,
                0.5,
                pop_size=int(params["pop_size"]),
                n_generations=1000,
                crossover_prob=float(params["crossover_prob"]),
                mutation_prob=float(params["mutation_prob"]),
                seed=seed,
                seeds=seeds,
                block_xover=bool(params["block_xover"]),
                corridor_mut=bool(params["corridor_mut"]),
                max_evals=max_evals,
            )
            dt = time.perf_counter() - t0
            ev = evaluate(inst, ind.routes, H)
            feasible = bool(ev["feasible"])
            hv = float(hypervolume_2d(np.array([ev["objs"]], dtype=float)))
            fcov_norm = float(ev["f_cov_norm"])
            fben_norm = float(ev["f_ben_norm"])
            score = hv
        elif algo == "GA":
            sol = ga(
                inst,
                pop_size=int(params["pop_size"]),
                n_generations=1000,
                crossover_prob=float(params["crossover_prob"]),
                mutation_prob=float(params["mutation_prob"]),
                seed=seed,
                max_evals=max_evals,
            )
            dt = time.perf_counter() - t0
            ev = evaluate(inst, sol.routes, H)
            feasible = bool(ev["feasible"])
            hv = float(hypervolume_2d(np.array([ev["objs"]], dtype=float)))
            fcov_norm = float(ev["f_cov_norm"])
            fben_norm = float(ev["f_ben_norm"])
            score = fcov_norm
        elif algo == "MO-ACO":
            arch, _ = mo_aco(
                inst,
                H,
                G=1000,
                A=int(params["A"]),
                q0=float(params["q0"]),
                alpha=float(params["alpha"]),
                beta=float(params["beta"]),
                rho=float(params["rho"]),
                eps_decay=float(params["eps_decay"]),
                nb=int(params["nb"]),
                seed=seed,
                seeds=seeds,
                max_evals=max_evals,
            )
            dt = time.perf_counter() - t0
            evs = [evaluate(inst, r, H) for _, r in arch.items]
            feasible = bool(evs) and all(bool(e["feasible"]) for e in evs)
            hv = float(hypervolume_2d(arch.points()))
            fcov_norm = max(float(e["f_cov_norm"]) for e in evs) if evs else 0.0
            fben_norm = max(float(e["f_ben_norm"]) for e in evs) if evs else 0.0
            score = hv
        elif algo == "ACO":
            sol = aco(
                inst,
                G=1000,
                A=int(params["A"]),
                q0=float(params["q0"]),
                alpha=float(params["alpha"]),
                beta=float(params["beta"]),
                rho=float(params["rho"]),
                eps_decay=float(params["eps_decay"]),
                seed=seed,
                max_evals=max_evals,
            )
            dt = time.perf_counter() - t0
            ev = evaluate(inst, sol.routes, H)
            feasible = bool(ev["feasible"])
            hv = float(hypervolume_2d(np.array([ev["objs"]], dtype=float)))
            fcov_norm = float(ev["f_cov_norm"])
            fben_norm = float(ev["f_ben_norm"])
            score = fcov_norm
        else:
            raise ValueError(f"Thuat toan khong ho tro: {algo}")

        rows.append(
            {
                "img_id": img_id,
                "Size": size,
                "Budget": budget,
                "Config": cfg_name,
                "Algo": algo,
                "Cand_ID": cid,
                "Is_Default": is_default,
                "Metric": metric,
                "Score": round(score, 6),
                "HV": round(hv, 6),
                "fcov_pct": round(fcov_norm * 100.0, 4),
                "fben_pct": round(fben_norm * 100.0, 4),
                "Feasible": feasible,
                "Time_s": round(dt, 4),
            }
        )

    return rows, time.perf_counter() - t_inst0


def _atomic_write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if not rows and fieldnames is None:
        return
    cols = fieldnames or list(rows[0].keys())
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        if rows:
            w.writerows(rows)
    os.replace(tmp_path, path)


def _atomic_write_json(path: Path, obj: dict) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def _read_raw_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.append(
                {
                    "img_id": r["img_id"],
                    "Size": r["Size"],
                    "Budget": r["Budget"],
                    "Config": r["Config"],
                    "Algo": r["Algo"],
                    "Cand_ID": int(r["Cand_ID"]),
                    "Is_Default": r["Is_Default"] == "True",
                    "Metric": r["Metric"],
                    "Score": float(r["Score"]),
                    "HV": float(r["HV"]),
                    "fcov_pct": float(r["fcov_pct"]),
                    "fben_pct": float(r["fben_pct"]),
                    "Feasible": r["Feasible"] == "True",
                    "Time_s": float(r["Time_s"]),
                }
            )
    return out


def _wilcoxon_pval(diff: np.ndarray) -> float:
    if diff.size == 0 or np.all(np.abs(diff) <= 1e-12):
        return 1.0
    try:
        res = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        val = float(res.pvalue)
        return val if np.isfinite(val) else 1.0
    except ValueError:
        return 1.0


def _summarize_and_save(
    raw_rows: list[dict],
    cand_specs: list[tuple[str, int, bool, str, dict]],
    val_imgs: list[str],
    n_instances: int,
    max_evals: int,
    out_prefix: str,
) -> None:
    params_lookup = {(a, cid): params for a, cid, _, _, params in cand_specs}
    metric_lookup = {(a, cid): metric for a, cid, _, metric, _ in cand_specs}

    summary_rows: list[dict] = []
    best_json: dict = {}

    for algo in ALGOS:
        algo_rows = [r for r in raw_rows if r["Algo"] == algo]
        if not algo_rows:
            continue

        by_cid: dict[int, list[dict]] = {}
        for r in algo_rows:
            by_cid.setdefault(r["Cand_ID"], []).append(r)

        def_items = {
            (r["img_id"], r["Config"]): float(r["Score"]) for r in by_cid.get(0, [])
        }
        def_scores_all = [float(r["Score"]) for r in by_cid.get(0, [])]
        def_mean_score = float(np.mean(def_scores_all)) if def_scores_all else 0.0

        algo_summary: list[dict] = []
        for cid, items in sorted(by_cid.items()):
            cand_map = {(r["img_id"], r["Config"]): float(r["Score"]) for r in items}
            common_keys = sorted(set(cand_map.keys()) & set(def_items.keys()))
            if common_keys:
                diffs = np.array([cand_map[k] - def_items[k] for k in common_keys], dtype=float)
                wins = int(np.sum(diffs > 1e-12))
                losses = int(np.sum(diffs < -1e-12))
                ties = int(np.sum(np.abs(diffs) <= 1e-12))
                pval = 1.0 if cid == 0 else _wilcoxon_pval(diffs)
            else:
                wins, ties, losses, pval = 0, len(items), 0, 1.0

            scores = np.array([r["Score"] for r in items], dtype=float)
            score_mean = float(np.mean(scores))
            delta_pct = (
                (score_mean - def_mean_score) / def_mean_score * 100.0
                if def_mean_score > 0
                else 0.0
            )
            algo_summary.append(
                {
                    "Algo": algo,
                    "Cand_ID": cid,
                    "Is_Default": cid == 0,
                    "Metric": metric_lookup[(algo, cid)],
                    "N_Instances": len(items),
                    "Score_Mean": round(score_mean, 6),
                    "Score_Std": round(float(np.std(scores)), 6),
                    "HV_Mean": round(float(np.mean([r["HV"] for r in items])), 6),
                    "fcov_pct_Mean": round(float(np.mean([r["fcov_pct"] for r in items])), 3),
                    "fben_pct_Mean": round(float(np.mean([r["fben_pct"] for r in items])), 3),
                    "All_Feasible": all(bool(r["Feasible"]) for r in items),
                    "Time_Mean_s": round(float(np.mean([r["Time_s"] for r in items])), 3),
                    "Delta_vs_Default_pct": round(delta_pct, 3),
                    "Wins_vs_Default": wins,
                    "Ties_vs_Default": ties,
                    "Losses_vs_Default": losses,
                    "Wilcoxon_p_vs_Default": round(pval, 6),
                    "Params_JSON": json.dumps(params_lookup[(algo, cid)], sort_keys=True),
                }
            )

        algo_summary.sort(key=lambda r: (-r["Score_Mean"], r["Time_Mean_s"], r["Cand_ID"]))
        summary_rows.extend(algo_summary)

        winner = algo_summary[0]
        def_row = next((r for r in algo_summary if r["Cand_ID"] == 0), winner)
        best_json[algo] = {
            "metric": winner["Metric"],
            "val_imgs": val_imgs,
            "n_instances": n_instances,
            "max_evals": max_evals,
            "default_params": params_lookup[(algo, 0)],
            "best_params": params_lookup[(algo, winner["Cand_ID"])],
            "winner_cand_id": winner["Cand_ID"],
            "val_default_score": def_row["Score_Mean"],
            "val_best_score": winner["Score_Mean"],
            "improvement_pct": winner["Delta_vs_Default_pct"],
            "wilcoxon_p_vs_default": winner["Wilcoxon_p_vs_Default"],
            "wins_vs_default": winner["Wins_vs_Default"],
            "ties_vs_default": winner["Ties_vs_Default"],
            "losses_vs_default": winner["Losses_vs_Default"],
            "val_default_hv": def_row["HV_Mean"],
            "val_best_hv": winner["HV_Mean"],
            "val_default_fcov_pct": def_row["fcov_pct_Mean"],
            "val_best_fcov_pct": winner["fcov_pct_Mean"],
            "all_feasible": bool(winner["All_Feasible"]),
        }

    summary_path = TUNE_DIR / f"{out_prefix}_summary.csv"
    _atomic_write_csv(summary_path, summary_rows)

    by_cfg_rows: list[dict] = []
    grouped_cfg: dict[tuple[str, str, int], list[dict]] = {}
    for r in raw_rows:
        grouped_cfg.setdefault((r["Algo"], r["Config"], r["Cand_ID"]), []).append(r)

    for algo in ALGOS:
        cfgs = sorted({k[1] for k in grouped_cfg if k[0] == algo})
        for cfg in cfgs:
            cids = sorted(
                {k[2] for k in grouped_cfg if k[0] == algo and k[1] == cfg},
                key=lambda c: -float(np.mean([x["Score"] for x in grouped_cfg[(algo, cfg, c)]])),
            )
            for cid in cids:
                items = grouped_cfg[(algo, cfg, cid)]
                by_cfg_rows.append(
                    {
                        "Algo": algo,
                        "Config": cfg,
                        "Cand_ID": cid,
                        "N_Instances": len(items),
                        "Score_Mean": round(float(np.mean([x["Score"] for x in items])), 6),
                        "HV_Mean": round(float(np.mean([x["HV"] for x in items])), 6),
                        "fcov_pct_Mean": round(float(np.mean([x["fcov_pct"] for x in items])), 3),
                        "fben_pct_Mean": round(float(np.mean([x["fben_pct"] for x in items])), 3),
                        "All_Feasible": all(bool(x["Feasible"]) for x in items),
                        "Time_Mean_s": round(float(np.mean([x["Time_s"] for x in items])), 3),
                    }
                )

    by_cfg_path = TUNE_DIR / f"{out_prefix}_by_config.csv"
    _atomic_write_csv(by_cfg_path, by_cfg_rows)

    best_name = (
        "best_params_val120.json"
        if out_prefix == "stage3_val120"
        else f"{out_prefix}_best_params.json"
    )
    best_path = TUNE_DIR / best_name
    _atomic_write_json(best_path, best_json)

    print(f"\nSaved summary: {summary_path}", flush=True)
    print(f"Saved by_config: {by_cfg_path}", flush=True)
    print(f"Saved best_params: {best_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Kiem chung mo rong Vong 3 tren nhieu anh val RescueNet"
    )
    ap.add_argument("--n-imgs", type=int, default=20)
    ap.add_argument("--max-evals", type=int, default=200)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--p", type=float, default=0.10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sizes", nargs="+", default=list(SIZES))
    ap.add_argument("--budgets", nargs="+", default=list(BUDGETS))
    ap.add_argument("--out-prefix", type=str, default="stage3_val120")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()

    TUNE_DIR.mkdir(parents=True, exist_ok=True)
    stage2_csv = TUNE_DIR / "tuning_stage2.csv"
    cand_specs = _load_candidates(stage2_csv, args.top_k)

    val_imgs, instances = _get_val_instances(args.n_imgs, args.sizes, args.budgets)
    total_instances = len(instances)

    print(
        f"Stage 3 Validation: {len(val_imgs)} val imgs x {len(args.sizes) * len(args.budgets)} configs = {total_instances} instances | max_evals={args.max_evals}, workers={args.workers}",
        flush=True,
    )
    by_algo_cids: dict[str, list[int]] = {a: [] for a in ALGOS}
    for a, cid, _, _, _ in cand_specs:
        by_algo_cids[a].append(cid)
    print(
        f"Loaded {len(cand_specs)} candidate sets: "
        + ", ".join(f"{a}={by_algo_cids[a]}" for a in ALGOS),
        flush=True,
    )

    raw_path = TUNE_DIR / f"{args.out_prefix}_raw.csv"
    expected_pairs = {(a, cid) for a, cid, _, _, _ in cand_specs}
    valid_inst_keys = {(img_id, f"{sz}_{bg}") for (_, _, img_id, sz, bg) in instances}

    if args.fresh:
        raw_rows: list[dict] = []
    else:
        raw_rows = _read_raw_csv(raw_path)

    # Loc checkpoint chi giu cac instance da du toan bo candidate sets
    by_inst: dict[tuple[str, str], list[dict]] = {}
    for r in raw_rows:
        k = (r["img_id"], r["Config"])
        if k in valid_inst_keys:
            by_inst.setdefault(k, []).append(r)

    completed_keys: set[tuple[str, str]] = set()
    kept_rows: list[dict] = []
    for k, items in by_inst.items():
        dedup = {(x["Algo"], x["Cand_ID"]): x for x in items}
        if set(dedup.keys()) == expected_pairs:
            completed_keys.add(k)
            kept_rows.extend(dedup.values())

    raw_rows = kept_rows
    pending = [
        inst_info
        for inst_info in instances
        if (inst_info[2], f"{inst_info[3]}_{inst_info[4]}") not in completed_keys
    ]

    print(
        f"Checkpoint: {len(completed_keys)}/{total_instances} instances done, {len(pending)} pending.",
        flush=True,
    )

    t_global = time.perf_counter()
    if pending:
        _set_prevent_sleep(True)
        try:
            tasks = [
                (
                    zpath,
                    member,
                    img_id,
                    sz,
                    bg,
                    cand_specs,
                    args.max_evals,
                    args.seed,
                    args.p,
                )
                for (zpath, member, img_id, sz, bg) in pending
            ]
            done_count = len(completed_keys)
            n_new_done = 0
            n_new_total = len(pending)
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                fut_map = {ex.submit(_eval_instance, t): t for t in tasks}
                for fut in as_completed(fut_map):
                    t_info = fut_map[fut]
                    img_id, sz, bg = t_info[2], t_info[3], t_info[4]
                    rows, wall_s = fut.result()
                    raw_rows.extend(rows)
                    _atomic_write_csv(raw_path, raw_rows, fieldnames=RAW_FIELDS)

                    done_count += 1
                    n_new_done += 1
                    elapsed_s = time.perf_counter() - t_global
                    eta_s = (
                        (elapsed_s / n_new_done) * (n_new_total - n_new_done)
                        if n_new_done > 0
                        else 0.0
                    )
                    print(
                        f"[{done_count}/{total_instances}] {img_id} {sz}_{bg} | wall={wall_s:.1f}s | elapsed={elapsed_s / 60.0:.1f}m | ETA={eta_s / 60.0:.1f}m",
                        flush=True,
                    )
        finally:
            _set_prevent_sleep(False)
    else:
        if not raw_path.exists():
            _atomic_write_csv(raw_path, raw_rows, fieldnames=RAW_FIELDS)

    _summarize_and_save(
        raw_rows=raw_rows,
        cand_specs=cand_specs,
        val_imgs=val_imgs,
        n_instances=total_instances,
        max_evals=args.max_evals,
        out_prefix=args.out_prefix,
    )
    print(f"FINISHED in {(time.perf_counter() - t_global) / 60.0:.2f}m.", flush=True)


if __name__ == "__main__":
    main()
