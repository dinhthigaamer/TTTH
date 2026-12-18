"""eval_logged.py - Chay danh gia tuan tu tung thuat toan tren tap test/ RescueNet
va ghi log day du lich su (t_giay, so_eval, mat_tran_Pareto) theo tung instance.

Uu diem:
- Chay rieng tung thuat toan lan luot cho den khi xong het N_imgs x 6 cau hinh.
- Ghi JSONL tung dong + fsync ngay sau moi instance (checkpoint & resume an toan).
- Luu trace day du de sau nay dung analyze_eval_logs.py cat bang / ve bieu do o
  moi moc 5s, 10s, 30s, 60s, 90s, 120s hoac theo NFE ma khong can chay lai.
"""
from __future__ import annotations

import argparse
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

warnings.filterwarnings("ignore", category=RuntimeWarning)

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from aco import aco, mo_aco
from common import Instance, UAV, evaluate, high_risk_mask, hypervolume_2d, pareto_filter
from ga import ga, ga_scalar, nsga2
from h_first import h_first
from heu_greedy import heu_greedy
from na_greedy import na_greedy
from svrec import svrec
from zigzag import zigzag

BUDGETS_ALL = ["blow", "bmedium", "bhigh"]
GREEDY_BASELINES = [
    ("Zig-Zag", zigzag),
    ("Na-Greedy", na_greedy),
    ("Heu-Greedy", heu_greedy),
    ("SVReC", svrec),
    ("H-First", None),
]
DEFAULT_ALGOS = ["greedy", "NSGA-II", "GA-weighted", "GA", "ACO", "MO-ACO"]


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


def _load_tuned_params(path_str: str | None) -> dict[str, dict]:
    if not path_str:
        return {}
    p = Path(path_str)
    if not p.exists():
        p = CODE_DIR / path_str
    if not p.exists():
        raise FileNotFoundError(f"Khong tim thay file tham so: {path_str}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    for algo, entry in raw.items():
        if isinstance(entry, dict) and "best_params" in entry:
            out[algo] = entry["best_params"]
        elif isinstance(entry, dict):
            out[algo] = entry
    return out


def _get_test_tasks(
    n_imgs: int, cfg_list: list[str], seed: int
) -> tuple[list[str], list[tuple[str, str, str, str, str, str]]]:
    z50 = CODE_DIR / "rescuenet_50x50.zip"
    z100 = CODE_DIR / "rescuenet_100x100.zip"
    seed_tag = f"_s{seed}.json"

    def scan(zpath: Path) -> dict[tuple[str, str], str]:
        mp: dict[tuple[str, str], str] = {}
        with zipfile.ZipFile(zpath) as zf:
            for n in zf.namelist():
                if "/test/" in n and n.endswith(seed_tag):
                    m = re.search(r"test/K6_(\w+)/rescuenet_(\d+)_", n)
                    if m:
                        mp[(m.group(1), m.group(2))] = n
        return mp

    m50 = scan(z50)
    m100 = scan(z100)
    common_imgs = sorted(
        set.intersection(
            *[set(img for (b, img) in m50 if b == bg) for bg in BUDGETS_ALL],
            *[set(img for (b, img) in m100 if b == bg) for bg in BUDGETS_ALL],
        ),
        key=int,
    )[:n_imgs]

    assert len(common_imgs) == n_imgs, (
        f"Khong du anh test chung: can {n_imgs}, tim thay {len(common_imgs)}"
    )

    # Sap xep 100x100 truoc, 50x50 sau (bhigh -> bmedium -> blow)
    def _cfg_order(cfg_name: str) -> tuple[int, int, str]:
        sz, bg = cfg_name.split("_", 1)
        sz_rank = 0 if sz == "100x100" else 1
        bg_rank = {"bhigh": 0, "bmedium": 1, "blow": 2}.get(bg, 3)
        return (sz_rank, bg_rank, cfg_name)

    ordered_cfgs = sorted(cfg_list, key=_cfg_order)
    tasks: list[tuple[str, str, str, str, str, str]] = []
    for cfg_name in ordered_cfgs:
        sz, bg = cfg_name.split("_", 1)
        zpath, mp = (str(z50), m50) if sz == "50x50" else (str(z100), m100)
        for img_id in common_imgs:
            tasks.append((zpath, mp[(bg, img_id)], img_id, sz, bg, cfg_name))
    return common_imgs, tasks


def _pts_to_list(pts: np.ndarray) -> list[list[float]]:
    if pts is None or len(pts) == 0:
        return []
    return [[round(float(x), 6), round(float(y), 6)] for x, y in pts]


def _run_one_task(
    task: tuple[str, str, str, str, str, str, str, dict, float | None, int | None, int, float]
) -> dict:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    (
        algo,
        zpath,
        member,
        img_id,
        size,
        budget,
        cfg_name,
        algo_params,
        time_limit,
        max_evals,
        seed,
        p,
    ) = task

    with zipfile.ZipFile(zpath) as zf:
        data = json.loads(zf.read(member))
    inst = _instance_from_dict(data)
    H = high_risk_mask(inst, p=p)

    base = {
        "img_id": img_id,
        "Size": size,
        "Budget": budget,
        "Config": cfg_name,
        "member": member,
        "K": inst.K,
        "D": round(inst.D, 2),
        "Total_W": round(float(inst.w.sum()), 4),
        "Total_WH": round(float(inst.w[H].sum()), 4),
        "H_cells": int(H.sum()),
    }

    if algo == "greedy":
        t_all = time.perf_counter()
        results: dict[str, dict] = {}
        for gname, fn in GREEDY_BASELINES:
            t0 = time.perf_counter()
            sol = h_first(inst, H) if gname == "H-First" else fn(inst)
            dt = time.perf_counter() - t0
            ev = evaluate(inst, sol.routes, H)
            results[gname] = {
                "fcov": round(float(ev["f_cov"]), 4),
                "fcov_norm": round(float(ev["f_cov_norm"]), 6),
                "fben": round(float(ev["f_ben"]), 4),
                "fben_norm": round(float(ev["f_ben_norm"]), 6),
                "H_cov": int(ev["H_covered"]),
                "pts": _pts_to_list(np.array([ev["objs"]], dtype=float)),
                "time": round(dt, 4),
                "feasible": bool(ev["feasible"]),
            }
        base["results"] = results
        base["wall_s"] = round(time.perf_counter() - t_all, 4)
        base["feasible"] = all(bool(v["feasible"]) for v in results.values())
        return base

    # Cac metaheuristic
    etrace: list = []
    if algo in ("NSGA-II", "GA-weighted", "MO-ACO"):
        seeds = [
            svrec(inst).routes,
            na_greedy(inst).routes,
            heu_greedy(inst).routes,
            h_first(inst, H).routes,
        ]
    else:
        seeds = None

    t0 = time.perf_counter()
    if algo == "NSGA-II":
        arch, _ = nsga2(
            inst,
            H,
            pop_size=int(algo_params.get("pop_size", 12)),
            n_generations=100000,
            crossover_prob=float(algo_params.get("crossover_prob", 0.885)),
            mutation_prob=float(algo_params.get("mutation_prob", 0.283)),
            seed=seed,
            seeds=seeds,
            block_xover=bool(algo_params.get("block_xover", True)),
            corridor_mut=bool(algo_params.get("corridor_mut", True)),
            time_limit=time_limit,
            max_evals=max_evals,
            eval_trace=etrace,
        )
        dt = time.perf_counter() - t0
        evs = [evaluate(inst, r, H) for _, r in arch.items]
        pts = arch.points()
        feasible = bool(evs) and all(bool(e["feasible"]) for e in evs)
        hv = float(hypervolume_2d(pts))
        fcov = max(float(e["f_cov"]) for e in evs) if evs else 0.0
        fcov_norm = max(float(e["f_cov_norm"]) for e in evs) if evs else 0.0
        fben = max(float(e["f_ben"]) for e in evs) if evs else 0.0
        fben_norm = max(float(e["f_ben_norm"]) for e in evs) if evs else 0.0
        h_cov = max(int(e["H_covered"]) for e in evs) if evs else 0
        front_n = int(len(pareto_filter(pts)))
        final_pts = _pts_to_list(pts)
    elif algo == "MO-ACO":
        arch, _ = mo_aco(
            inst,
            H,
            G=100000,
            A=int(algo_params.get("A", 20)),
            q0=float(algo_params.get("q0", 0.93)),
            alpha=float(algo_params.get("alpha", 0.546)),
            beta=float(algo_params.get("beta", 1.878)),
            rho=float(algo_params.get("rho", 0.089)),
            eps_decay=float(algo_params.get("eps_decay", 0.677)),
            nb=int(algo_params.get("nb", 10)),
            seed=seed,
            seeds=seeds,
            time_limit=time_limit,
            max_evals=max_evals,
            eval_trace=etrace,
        )
        dt = time.perf_counter() - t0
        evs = [evaluate(inst, r, H) for _, r in arch.items]
        pts = arch.points()
        feasible = bool(evs) and all(bool(e["feasible"]) for e in evs)
        hv = float(hypervolume_2d(pts))
        fcov = max(float(e["f_cov"]) for e in evs) if evs else 0.0
        fcov_norm = max(float(e["f_cov_norm"]) for e in evs) if evs else 0.0
        fben = max(float(e["f_ben"]) for e in evs) if evs else 0.0
        fben_norm = max(float(e["f_ben_norm"]) for e in evs) if evs else 0.0
        h_cov = max(int(e["H_covered"]) for e in evs) if evs else 0
        front_n = int(len(pareto_filter(pts)))
        final_pts = _pts_to_list(pts)
    elif algo == "GA-weighted":
        ind = ga_scalar(
            inst,
            H,
            0.5,
            0.5,
            pop_size=int(algo_params.get("pop_size", 12)),
            n_generations=100000,
            crossover_prob=float(algo_params.get("crossover_prob", 0.85)),
            mutation_prob=float(algo_params.get("mutation_prob", 0.40)),
            seed=seed,
            seeds=seeds,
            block_xover=bool(algo_params.get("block_xover", True)),
            corridor_mut=bool(algo_params.get("corridor_mut", True)),
            time_limit=time_limit,
            max_evals=max_evals,
            eval_trace=etrace,
        )
        dt = time.perf_counter() - t0
        ev = evaluate(inst, ind.routes, H)
        pts = np.array([ev["objs"]], dtype=float)
        feasible = bool(ev["feasible"])
        hv = float(hypervolume_2d(pts))
        fcov = float(ev["f_cov"])
        fcov_norm = float(ev["f_cov_norm"])
        fben = float(ev["f_ben"])
        fben_norm = float(ev["f_ben_norm"])
        h_cov = int(ev["H_covered"])
        front_n = 1
        final_pts = _pts_to_list(pts)
    elif algo == "GA":
        sol = ga(
            inst,
            pop_size=int(algo_params.get("pop_size", 12)),
            n_generations=100000,
            crossover_prob=float(algo_params.get("crossover_prob", 0.85)),
            mutation_prob=float(algo_params.get("mutation_prob", 0.40)),
            seed=seed,
            time_limit=time_limit,
            max_evals=max_evals,
            eval_trace=etrace,
            H_trace=H,
        )
        dt = time.perf_counter() - t0
        ev = evaluate(inst, sol.routes, H)
        pts = np.array([ev["objs"]], dtype=float)
        feasible = bool(ev["feasible"])
        hv = float(hypervolume_2d(pts))
        fcov = float(ev["f_cov"])
        fcov_norm = float(ev["f_cov_norm"])
        fben = float(ev["f_ben"])
        fben_norm = float(ev["f_ben_norm"])
        h_cov = int(ev["H_covered"])
        front_n = 1
        final_pts = _pts_to_list(pts)
    elif algo == "ACO":
        sol = aco(
            inst,
            G=100000,
            A=int(algo_params.get("A", 25)),
            q0=float(algo_params.get("q0", 0.817)),
            alpha=float(algo_params.get("alpha", 1.552)),
            beta=float(algo_params.get("beta", 3.897)),
            rho=float(algo_params.get("rho", 0.3)),
            eps_decay=float(algo_params.get("eps_decay", 0.642)),
            seed=seed,
            time_limit=time_limit,
            max_evals=max_evals,
            eval_trace=etrace,
            H_trace=H,
        )
        dt = time.perf_counter() - t0
        ev = evaluate(inst, sol.routes, H)
        pts = np.array([ev["objs"]], dtype=float)
        feasible = bool(ev["feasible"])
        hv = float(hypervolume_2d(pts))
        fcov = float(ev["f_cov"])
        fcov_norm = float(ev["f_cov_norm"])
        fben = float(ev["f_ben"])
        fben_norm = float(ev["f_ben_norm"])
        h_cov = int(ev["H_covered"])
        front_n = 1
        final_pts = _pts_to_list(pts)
    else:
        raise ValueError(f"Thuat toan khong ho tro: {algo}")

    total_evals = int(etrace[-1][1]) if etrace else 0
    base.update(
        {
            "Algo": algo,
            "feasible": feasible,
            "time_s": round(dt, 4),
            "total_evals": total_evals,
            "HV": round(hv, 6),
            "fcov": round(fcov, 4),
            "fcov_norm": round(fcov_norm, 6),
            "fben": round(fben, 4),
            "fben_norm": round(fben_norm, 6),
            "H_cov": h_cov,
            "front": front_n,
            "final_pts": final_pts,
            "trace": etrace,
        }
    )
    return base


def _load_existing_jsonl(path: Path, valid_keys: set[tuple[str, str]]) -> list[dict]:
    if not path.exists():
        return []
    recs_by_key: dict[tuple[str, str], dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            k = (str(rec.get("Config", "")), str(rec.get("img_id", "")))
            if k in valid_keys:
                recs_by_key[k] = rec
    return list(recs_by_key.values())


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Chay danh gia tuan tu tung thuat toan & ghi log hoi tu tren RescueNet test/"
    )
    ap.add_argument("--algos", nargs="+", default=list(DEFAULT_ALGOS))
    ap.add_argument("--time-limit", type=float, default=120.0)
    ap.add_argument("--max-evals", type=int, default=None)
    ap.add_argument("--n-imgs", type=int, default=30)
    ap.add_argument(
        "--configs",
        type=str,
        default="50x50_blow,50x50_bmedium,50x50_bhigh,100x100_blow,100x100_bmedium,100x100_bhigh",
    )
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--p", type=float, default=0.10)
    ap.add_argument("--params-json", type=str, default="tuning/best_params_val120.json")
    ap.add_argument("--out-dir", type=str, default="eval_logs/test180_time120s")
    ap.add_argument("--fresh", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = CODE_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_list = [c.strip() for c in args.configs.split(",") if c.strip()]
    tuned_params = _load_tuned_params(args.params_json) if args.params_json else {}
    common_imgs, instances = _get_test_tasks(args.n_imgs, cfg_list, args.seed)
    total_n = len(instances)
    valid_keys = {(cfg, img) for (_, _, img, _, _, cfg) in instances}

    meta = {
        "algos": args.algos,
        "time_limit": args.time_limit,
        "max_evals": args.max_evals,
        "n_imgs": args.n_imgs,
        "configs": cfg_list,
        "workers": args.workers,
        "seed": args.seed,
        "p": args.p,
        "params_json": args.params_json,
        "tuned_params": tuned_params,
        "test_imgs": common_imgs,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"Logged Evaluation: algos={args.algos} | {args.n_imgs} imgs x {len(cfg_list)} cfgs = {total_n} instances",
        flush=True,
    )
    print(
        f"Limits: time_limit={args.time_limit}s, max_evals={args.max_evals}, workers={args.workers}, out_dir={out_dir}",
        flush=True,
    )
    if tuned_params:
        print(f"Loaded tuned params from {args.params_json}:", flush=True)
        for k, v in tuned_params.items():
            print(f"  {k:<12}: {v}", flush=True)

    t_global = time.perf_counter()
    _set_prevent_sleep(True)
    try:
        for algo in args.algos:
            jsonl_path = out_dir / f"{algo}.jsonl"
            existing = [] if args.fresh else _load_existing_jsonl(jsonl_path, valid_keys)
            done_keys = {(r["Config"], str(r["img_id"])) for r in existing}
            pending = [t for t in instances if (t[5], str(t[2])) not in done_keys]

            if not pending:
                print(f"[{algo}] Already completed {len(existing)}/{total_n} in {jsonl_path.name}. Skipping.", flush=True)
                continue

            if args.fresh or not jsonl_path.exists():
                mode = "w"
            else:
                mode = "a"

            print(
                f"\n=== [{algo}] Running {len(pending)} pending / {total_n} total instances ({len(done_keys)} cached) ===",
                flush=True,
            )

            algo_params = tuned_params.get(algo, {})
            t_algo = time.perf_counter()
            done_count = len(done_keys)
            new_done = 0
            all_recs = list(existing)

            tasks = [
                (
                    algo,
                    zpath,
                    member,
                    img_id,
                    sz,
                    bg,
                    cfg_name,
                    algo_params,
                    args.time_limit,
                    args.max_evals,
                    args.seed,
                    args.p,
                )
                for (zpath, member, img_id, sz, bg, cfg_name) in pending
            ]

            with jsonl_path.open(mode, encoding="utf-8") as jf:
                if args.workers <= 1:
                    for t in tasks:
                        rec = _run_one_task(t)
                        jf.write(json.dumps(rec, separators=(",", ":")) + "\n")
                        jf.flush()
                        os.fsync(jf.fileno())
                        all_recs.append(rec)
                        done_count += 1
                        new_done += 1
                        el = time.perf_counter() - t_algo
                        eta = (el / new_done) * (len(tasks) - new_done)
                        if algo == "greedy":
                            print(
                                f"[{algo}] [{done_count}/{total_n}] {rec['Config']} img={rec['img_id']} | wall={rec['wall_s']:.2f}s | feas={rec['feasible']}",
                                flush=True,
                            )
                        else:
                            print(
                                f"[{algo}] [{done_count}/{total_n}] {rec['Config']} img={rec['img_id']} | t={rec['time_s']:.1f}s | evals={rec['total_evals']} | HV={rec['HV']:.5f} | fcov={rec['fcov_norm']*100:.1f}% | elapsed={el/60:.1f}m | ETA={eta/60:.1f}m",
                                flush=True,
                            )
                else:
                    with ProcessPoolExecutor(max_workers=args.workers) as ex:
                        futs = [ex.submit(_run_one_task, t) for t in tasks]
                        for fut in as_completed(futs):
                            rec = fut.result()
                            jf.write(json.dumps(rec, separators=(",", ":")) + "\n")
                            jf.flush()
                            os.fsync(jf.fileno())
                            all_recs.append(rec)
                            done_count += 1
                            new_done += 1
                            el = time.perf_counter() - t_algo
                            eta = (el / new_done) * (len(tasks) - new_done)
                            if algo == "greedy":
                                print(
                                    f"[{algo}] [{done_count}/{total_n}] {rec['Config']} img={rec['img_id']} | wall={rec['wall_s']:.2f}s | feas={rec['feasible']}",
                                    flush=True,
                                )
                            else:
                                print(
                                    f"[{algo}] [{done_count}/{total_n}] {rec['Config']} img={rec['img_id']} | t={rec['time_s']:.1f}s | evals={rec['total_evals']} | HV={rec['HV']:.5f} | fcov={rec['fcov_norm']*100:.1f}% | elapsed={el/60:.1f}m | ETA={eta/60:.1f}m",
                                    flush=True,
                                )

            wall_m = (time.perf_counter() - t_algo) / 60.0
            n_feas = sum(1 for r in all_recs if r.get("feasible", False))
            if algo == "greedy":
                sv_cov = float(np.mean([r["results"]["SVReC"]["fcov_norm"] * 100.0 for r in all_recs]))
                hf_cov = float(np.mean([r["results"]["H-First"]["fcov_norm"] * 100.0 for r in all_recs]))
                print(
                    f"[{algo}] COMPLETE in {wall_m:.2f}m | N={len(all_recs)} | Feasible={n_feas}/{len(all_recs)} | SVReC_fcov={sv_cov:.2f}% | H-First_fcov={hf_cov:.2f}%",
                    flush=True,
                )
            else:
                hv_m = float(np.mean([r["HV"] for r in all_recs]))
                fcov_m = float(np.mean([r["fcov_norm"] * 100.0 for r in all_recs]))
                ev_m = float(np.mean([r["total_evals"] for r in all_recs]))
                print(
                    f"[{algo}] COMPLETE in {wall_m:.2f}m | N={len(all_recs)} | Feasible={n_feas}/{len(all_recs)} | HV_mean={hv_m:.5f} | fcov={fcov_m:.2f}% | evals_mean={ev_m:.1f}",
                    flush=True,
                )
    finally:
        _set_prevent_sleep(False)

    print(f"\nALL ALGORITHMS FINISHED in {(time.perf_counter() - t_global) / 60.0:.2f}m!", flush=True)


if __name__ == "__main__":
    main()
