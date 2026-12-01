"""tune_hyperparams.py - Tinh chinh sieu tham so tren tap val/ cua RescueNet
bang Latin Hypercube Sampling (LHS) + Successive Halving (2-Stage Racing).

Giu cung ngan sach cong bang max_evals = 200, seed = 42, p = 0.10.
Tuyet doi khong dung den tap test/.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.stats import qmc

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
MAX_EVALS = 200
SEED = 42
N_CANDS = 16  # 1 mac dinh + 15 LHS
TOP_K_STAGE2 = 4

# Bo nho dem trong tung worker
_WORKER_INSTANCES: dict[tuple[str, int], tuple[Instance, np.ndarray, list]] = {}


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


def _get_val_maps():
    z50 = CODE_DIR / "rescuenet_50x50.zip"
    z100 = CODE_DIR / "rescuenet_100x100.zip"

    def scan(zpath: Path) -> dict[tuple[str, str], str]:
        mp: dict[tuple[str, str], str] = {}
        with zipfile.ZipFile(zpath) as zf:
            for n in zf.namelist():
                if "/val/" in n and n.endswith("_s42.json"):
                    m = re.search(r"val/K6_(\w+)/rescuenet_(\d+)_", n)
                    if m:
                        mp[(m.group(1), m.group(2))] = n
        return mp

    m50 = scan(z50)
    m100 = scan(z100)
    common = sorted(
        set.intersection(
            *[set(img for (b, img) in m50 if b == bg) for bg in BUDGETS],
            *[set(img for (b, img) in m100 if b == bg) for bg in BUDGETS],
        ),
        key=int,
    )
    assert len(common) >= 5, f"Khong du anh val chung: {len(common)}"
    return z50, z100, m50, m100, common[:2], common[2:5]


def _init_worker(stage1_specs: list[tuple[str, str, str]], stage2_specs: list[tuple[str, str, str]]):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    _WORKER_INSTANCES.clear()
    zcache: dict[str, zipfile.ZipFile] = {}
    try:
        for stage_tag, specs in [("s1", stage1_specs), ("s2", stage2_specs)]:
            for idx, (zpath, member, _cfg) in enumerate(specs):
                if zpath not in zcache:
                    zcache[zpath] = zipfile.ZipFile(zpath)
                data = json.loads(zcache[zpath].read(member))
                inst = _instance_from_dict(data)
                H = high_risk_mask(inst, p=0.10)
                seeds = [
                    svrec(inst).routes,
                    na_greedy(inst).routes,
                    heu_greedy(inst).routes,
                    h_first(inst, H).routes,
                ]
                _WORKER_INSTANCES[(stage_tag, idx)] = (inst, H, seeds)
    finally:
        for zf in zcache.values():
            zf.close()


def _eval_one_task(task: tuple[str, int, dict, str, int]) -> dict:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    algo, cand_id, params, stage_tag, inst_idx = task
    inst, H, seeds = _WORKER_INSTANCES[(stage_tag, inst_idx)]

    t0 = time.perf_counter()
    if algo == "NSGA-II":
        arch, _ = nsga2(
            inst,
            H,
            pop_size=int(params["pop_size"]),
            n_generations=1000,
            crossover_prob=float(params["crossover_prob"]),
            mutation_prob=float(params["mutation_prob"]),
            seed=SEED,
            seeds=seeds,
            block_xover=bool(params["block_xover"]),
            corridor_mut=bool(params["corridor_mut"]),
            max_evals=MAX_EVALS,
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
            seed=SEED,
            seeds=seeds,
            block_xover=bool(params["block_xover"]),
            corridor_mut=bool(params["corridor_mut"]),
            max_evals=MAX_EVALS,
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
            seed=SEED,
            max_evals=MAX_EVALS,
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
            seed=SEED,
            seeds=seeds,
            max_evals=MAX_EVALS,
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
            seed=SEED,
            max_evals=MAX_EVALS,
        )
        dt = time.perf_counter() - t0
        ev = evaluate(inst, sol.routes, H)
        feasible = bool(ev["feasible"])
        hv = float(hypervolume_2d(np.array([ev["objs"]], dtype=float)))
        fcov_norm = float(ev["f_cov_norm"])
        fben_norm = float(ev["f_ben_norm"])
        score = fcov_norm
    else:
        raise ValueError(algo)

    return {
        "cand_id": cand_id,
        "inst_idx": inst_idx,
        "score": score,
        "hv": hv,
        "fcov_norm": fcov_norm,
        "fben_norm": fben_norm,
        "feasible": feasible,
        "time": dt,
    }


def _generate_candidates(algo: str) -> list[dict]:
    pop_choices = [8, 12, 16, 20, 25]
    nb_choices = [5, 10, 15]

    if algo in ("NSGA-II", "GA-weighted"):
        default = {
            "pop_size": 12,
            "crossover_prob": 0.85,
            "mutation_prob": 0.40,
            "block_xover": True,
            "corridor_mut": True,
        }
        u = qmc.LatinHypercube(d=5, seed=2026 + (0 if algo == "NSGA-II" else 1)).random(N_CANDS - 1)
        cands = [default]
        for row in u:
            cands.append(
                {
                    "pop_size": pop_choices[min(4, int(row[0] * 5))],
                    "crossover_prob": round(float(0.55 + row[1] * 0.40), 3),
                    "mutation_prob": round(float(0.15 + row[2] * 0.60), 3),
                    "block_xover": bool(row[3] >= 0.5),
                    "corridor_mut": bool(row[4] >= 0.5),
                }
            )
        return cands

    if algo == "GA":
        default = {"pop_size": 12, "crossover_prob": 0.85, "mutation_prob": 0.40}
        u = qmc.LatinHypercube(d=3, seed=2028).random(N_CANDS - 1)
        cands = [default]
        for row in u:
            cands.append(
                {
                    "pop_size": pop_choices[min(4, int(row[0] * 5))],
                    "crossover_prob": round(float(0.55 + row[1] * 0.40), 3),
                    "mutation_prob": round(float(0.15 + row[2] * 0.60), 3),
                }
            )
        return cands

    if algo == "MO-ACO":
        default = {"A": 20, "q0": 0.70, "alpha": 1.00, "beta": 2.00, "rho": 0.10, "eps_decay": 0.50, "nb": 10}
        u = qmc.LatinHypercube(d=7, seed=2029).random(N_CANDS - 1)
        cands = [default]
        for row in u:
            cands.append(
                {
                    "A": pop_choices[min(4, int(row[0] * 5))],
                    "q0": round(float(0.30 + row[1] * 0.65), 3),
                    "alpha": round(float(0.50 + row[2] * 1.50), 3),
                    "beta": round(float(1.00 + row[3] * 3.00), 3),
                    "rho": round(float(0.05 + row[4] * 0.25), 3),
                    "eps_decay": round(float(0.20 + row[5] * 0.50), 3),
                    "nb": nb_choices[min(2, int(row[6] * 3))],
                }
            )
        return cands

    if algo == "ACO":
        default = {"A": 20, "q0": 0.70, "alpha": 1.00, "beta": 2.00, "rho": 0.10, "eps_decay": 0.50}
        u = qmc.LatinHypercube(d=6, seed=2030).random(N_CANDS - 1)
        cands = [default]
        for row in u:
            cands.append(
                {
                    "A": pop_choices[min(4, int(row[0] * 5))],
                    "q0": round(float(0.30 + row[1] * 0.65), 3),
                    "alpha": round(float(0.50 + row[2] * 1.50), 3),
                    "beta": round(float(1.00 + row[3] * 3.00), 3),
                    "rho": round(float(0.05 + row[4] * 0.25), 3),
                    "eps_decay": round(float(0.20 + row[5] * 0.50), 3),
                }
            )
        return cands

    raise ValueError(algo)


def _aggregate_stage(algo: str, stage: int, cands: list[dict], res_list: list[dict], n_inst: int) -> list[dict]:
    by_cid: dict[int, list[dict]] = {}
    for r in res_list:
        by_cid.setdefault(r["cand_id"], []).append(r)

    summary = []
    for cid, items in sorted(by_cid.items()):
        assert len(items) == n_inst
        assert all(x["feasible"] for x in items), f"{algo} cand {cid} infeasible!"
        summary.append(
            {
                "Algo": algo,
                "Stage": stage,
                "Cand_ID": cid,
                "Is_Default": cid == 0,
                "Metric": "HV" if algo in ("NSGA-II", "GA-weighted", "MO-ACO") else "f_cov_norm",
                "Score_Mean": round(float(np.mean([x["score"] for x in items])), 6),
                "HV_Mean": round(float(np.mean([x["hv"] for x in items])), 6),
                "fcov_pct_Mean": round(float(np.mean([x["fcov_norm"] for x in items])) * 100.0, 3),
                "fben_pct_Mean": round(float(np.mean([x["fben_norm"] for x in items])) * 100.0, 3),
                "All_Feasible": all(x["feasible"] for x in items),
                "Time_Mean_s": round(float(np.mean([x["time"] for x in items])), 3),
                "Params_JSON": json.dumps(cands[cid], sort_keys=True),
            }
        )
    summary.sort(key=lambda r: (-r["Score_Mean"], r["Time_Mean_s"], r["Cand_ID"]))
    return summary


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _read_csv_typed(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.append(
                {
                    "Algo": r["Algo"],
                    "Stage": int(r["Stage"]),
                    "Cand_ID": int(r["Cand_ID"]),
                    "Is_Default": r["Is_Default"] == "True",
                    "Metric": r["Metric"],
                    "Score_Mean": float(r["Score_Mean"]),
                    "HV_Mean": float(r["HV_Mean"]),
                    "fcov_pct_Mean": float(r["fcov_pct_Mean"]),
                    "fben_pct_Mean": float(r["fben_pct_Mean"]),
                    "All_Feasible": r["All_Feasible"] == "True",
                    "Time_Mean_s": float(r["Time_Mean_s"]),
                    "Params_JSON": r["Params_JSON"],
                }
            )
    return out


def main():
    ap = argparse.ArgumentParser(description="Tuning sieu tham so tren tap val RescueNet")
    ap.add_argument("--fresh", action="store_true", help="Chay lai tu dau, bo qua checkpoint cu")
    args = ap.parse_args()

    TUNE_DIR.mkdir(parents=True, exist_ok=True)
    z50, z100, m50, m100, s1_imgs, s2_imgs = _get_val_maps()

    s1_specs = [(str(z50), m50[(bg, img)], f"50x50_{bg}") for img in s1_imgs for bg in BUDGETS]
    s2_specs = (
        [(str(z50), m50[(bg, img)], f"50x50_{bg}") for img in s2_imgs for bg in BUDGETS]
        + [(str(z100), m100[(bg, img)], f"100x100_{bg}") for img in s2_imgs for bg in BUDGETS]
    )

    print(f"Val Stage 1 imgs (50x50): {s1_imgs} -> {len(s1_specs)} instances", flush=True)
    print(f"Val Stage 2 imgs (50x50 + 100x100): {s2_imgs} -> {len(s2_specs)} instances", flush=True)

    algos = ["GA", "GA-weighted", "NSGA-II", "ACO", "MO-ACO"]
    s1_csv = TUNE_DIR / "tuning_stage1.csv"
    s2_csv = TUNE_DIR / "tuning_stage2.csv"
    bp_json = TUNE_DIR / "best_params.json"

    if args.fresh:
        all_s1_rows, all_s2_rows, best_params = [], [], {}
    else:
        all_s1_rows = _read_csv_typed(s1_csv)
        all_s2_rows = _read_csv_typed(s2_csv)
        best_params = json.loads(bp_json.read_text(encoding="utf-8")) if bp_json.exists() else {}
        if best_params:
            print(f"Resume from checkpoint: done={list(best_params.keys())}", flush=True)

    pending = [a for a in algos if a not in best_params]
    if not pending:
        print(f"All algorithms already in {bp_json}! Pass --fresh to rerun.", flush=True)
        return

    t_global = time.perf_counter()
    with ProcessPoolExecutor(max_workers=10, initializer=_init_worker, initargs=(s1_specs, s2_specs)) as ex:
        for algo in pending:
            t_algo = time.perf_counter()
            cands = _generate_candidates(algo)

            # --- Vong 1: 16 bo tren 6 instances 50x50 val (nap tu checkpoint neu du) ---
            cached_s1 = [r for r in all_s1_rows if r["Algo"] == algo]
            if len(cached_s1) == len(cands):
                s1_sum = sorted(cached_s1, key=lambda r: (-r["Score_Mean"], r["Time_Mean_s"], r["Cand_ID"]))
                print(f"[{algo}] Loaded Stage 1 ({len(s1_sum)} rows) from checkpoint.", flush=True)
            else:
                all_s1_rows = [r for r in all_s1_rows if r["Algo"] != algo]
                tasks_s1 = [
                    (algo, cid, cands[cid], "s1", i)
                    for cid in range(len(cands))
                    for i in range(len(s1_specs))
                ]
                res_s1 = []
                futs = [ex.submit(_eval_one_task, t) for t in tasks_s1]
                for fut in as_completed(futs):
                    res_s1.append(fut.result())

                s1_sum = _aggregate_stage(algo, 1, cands, res_s1, len(s1_specs))
                all_s1_rows.extend(s1_sum)
                _write_csv(s1_csv, all_s1_rows)

            top_cids = [r["Cand_ID"] for r in s1_sum[:TOP_K_STAGE2]]
            if 0 not in top_cids:
                top_cids.append(0)  # Luon giu bo mac dinh de doi chung o Vong 2

            print(
                f"[{algo}] Stage 1 done in {time.perf_counter() - t_algo:.1f}s | "
                f"Top1={s1_sum[0]['Cand_ID']} ({s1_sum[0]['Score_Mean']:.5f}) | "
                f"Advancing to Stage 2: {top_cids}",
                flush=True,
            )

            # --- Vong 2: Chung ket tren 18 instances (50x50 + 100x100 val) ---
            t_s2 = time.perf_counter()
            all_s2_rows = [r for r in all_s2_rows if r["Algo"] != algo]
            tasks_s2 = [
                (algo, cid, cands[cid], "s2", i)
                for cid in top_cids
                for i in range(len(s2_specs))
            ]
            res_s2 = []
            futs2 = [ex.submit(_eval_one_task, t) for t in tasks_s2]
            for fut in as_completed(futs2):
                res_s2.append(fut.result())

            s2_sum = _aggregate_stage(algo, 2, cands, res_s2, len(s2_specs))
            all_s2_rows.extend(s2_sum)
            _write_csv(s2_csv, all_s2_rows)

            winner = s2_sum[0]
            default_row = [r for r in s2_sum if r["Is_Default"]][0]
            def_score = default_row["Score_Mean"]
            win_score = winner["Score_Mean"]
            imp_pct = (win_score - def_score) / def_score * 100.0 if def_score > 0 else 0.0

            best_params[algo] = {
                "metric": winner["Metric"],
                "val_stage1_imgs": s1_imgs,
                "val_stage2_imgs": s2_imgs,
                "default_params": cands[0],
                "best_params": cands[winner["Cand_ID"]],
                "winner_cand_id": winner["Cand_ID"],
                "val_stage2_default_score": def_score,
                "val_stage2_best_score": win_score,
                "improvement_pct": round(imp_pct, 3),
                "val_stage2_default_hv": default_row["HV_Mean"],
                "val_stage2_best_hv": winner["HV_Mean"],
                "val_stage2_default_fcov_pct": default_row["fcov_pct_Mean"],
                "val_stage2_best_fcov_pct": winner["fcov_pct_Mean"],
                "all_feasible": bool(winner["All_Feasible"]),
            }
            with bp_json.open("w", encoding="utf-8") as jf:
                json.dump(best_params, jf, indent=2, ensure_ascii=False)

            print(
                f"[{algo}] Stage 2 done in {time.perf_counter() - t_s2:.1f}s | "
                f"Winner=cand#{winner['Cand_ID']} {cands[winner['Cand_ID']]} | "
                f"{winner['Metric']}: {def_score:.5f} -> {win_score:.5f} ({imp_pct:+.2f}%)",
                flush=True,
            )

    print(f"ALL TUNING FINISHED in {time.perf_counter() - t_global:.1f}s! Files saved in {TUNE_DIR}", flush=True)


if __name__ == "__main__":
    main()
