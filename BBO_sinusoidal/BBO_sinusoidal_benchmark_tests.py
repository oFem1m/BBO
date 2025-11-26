from __future__ import annotations

import argparse
import json
import math
import os
import statistics as stats
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Any, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor, as_completed

from test_functions import sphere, rastrigin, ackley, bukin6

from BBO_sinusoidal import BBOConfig as BBOConfigSin, BBO_Sinusoidal
from BBO_sinusoidal_modified import BBOConfigSinModified, BBO_Sinusoidal_Modified


def gens_from_budget(pop_size: int, budget: int) -> int | None:
    if budget is None or budget <= 0:
        return None
    g = max(1, budget // pop_size - 1)
    return int(g)


@dataclass
class Problem:
    name: str
    func: Callable[[np.ndarray], np.ndarray]
    dims: int
    bounds: Any
    f_star: float
    tol: float

    @property
    def key(self) -> str:
        return f"{self.name}_d{self.dims}"


def default_problems() -> List[Problem]:
    probs: List[Problem] = []

    for d in [2, 10, 30, 50]:
        probs.append(Problem("Sphere", sphere, d, (-5.12, 5.12), 0.0, 1e-4))

    ras_tol = {2: 5e-2, 10: 1e-1, 30: 5e-1, 50: 1.0}
    for d in [2, 10, 30, 50]:
        probs.append(Problem("Rastrigin", rastrigin, d, (-5.12, 5.12), 0.0, ras_tol[d]))

    ack_tol = {2: 5e-3, 10: 1e-2, 30: 5e-2, 50: 1e-1}
    for d in [2, 10, 30, 50]:
        probs.append(Problem("Ackley", ackley, d, (-32.768, 32.768), 0.0, ack_tol[d]))

    probs.append(Problem("Bukin6", bukin6, 2, [(-15.0, -5.0), (-3.0, 3.0)], 0.0, 1e-3))

    return probs


def _parse_problem_id(problem_id: str) -> Tuple[str, int]:
    name, d = problem_id.split("_d")
    return name, int(d)


def load_best_params_sinusoidal(path: str) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """
    Читает bbo_sinusoidal_best_params.txt вида:
    Rastrigin_d10   | pop= 80, mut=0.0200, elites= 2, gens= 200 | mean_best=...
    """
    res: Dict[Tuple[str, int], Dict[str, Any]] = {}
    if not os.path.isfile(path):
        return res

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("==="):
                continue
            if "|" not in line:
                continue

            left, rest = line.split("|", 1)
            pid = left.strip()
            name, dims = _parse_problem_id(pid)

            first_block = rest.split("|")[0]
            parts = [p.strip() for p in first_block.split(",")]

            vals: Dict[str, str] = {}
            for p in parts:
                if "=" not in p:
                    continue
                k, v = [x.strip() for x in p.split("=", 1)]
                vals[k] = v

            try:
                pop = int(vals.get("pop"))
                mut = float(vals.get("mut"))
                elites = int(vals.get("elites"))
            except Exception:
                continue

            res[(name, dims)] = {
                "pop_size": pop,
                "mutation_rate": mut,
                "elite_count": elites,
            }

    return res


def load_best_params_sinusoidal_modified(path: str) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """
    Читает bbo_sinusoidal_modified_best_params.txt вида:
    Rastrigin_d10   | pop=..., mut_start=..., mut_end=..., elites=.., stag=..,
                      restart_frac=.., boost=.., LS=on/off, LS_int=.., LS_cnt=..,
                      LS_steps=.., LS_step_start=.., LS_step_end=.., gens=... | ...
    """
    res: Dict[Tuple[str, int], Dict[str, Any]] = {}
    if not os.path.isfile(path):
        return res

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("==="):
                continue
            if "|" not in line:
                continue

            left, rest = line.split("|", 1)
            pid = left.strip()
            name, dims = _parse_problem_id(pid)

            first_block = rest.split("|")[0]
            parts = [p.strip() for p in first_block.split(",")]

            vals: Dict[str, str] = {}
            for p in parts:
                if "=" not in p:
                    continue
                k, v = [x.strip() for x in p.split("=", 1)]
                vals[k] = v

            try:
                pop = int(vals.get("pop"))
                mut_start = float(vals.get("mut_start"))
                mut_end = float(vals.get("mut_end"))
                elites = int(vals.get("elites"))
                stag = int(vals.get("stag"))
                restart_frac = float(vals.get("restart_frac"))
                boost = float(vals.get("boost"))
            except Exception:
                continue

            ls_flag = vals.get("LS", "off").lower()
            enable_local_search = ls_flag in ("on", "true", "1", "yes")

            def _get_int(key: str, default: int) -> int:
                try:
                    return int(vals[key])
                except Exception:
                    return default

            def _get_float(key: str, default: float) -> float:
                try:
                    return float(vals[key])
                except Exception:
                    return default

            ls_interval = _get_int("LS_int", 20)
            ls_count = _get_int("LS_cnt", 2)
            ls_steps = _get_int("LS_steps", 20)
            ls_step_start = _get_float("LS_step_start", 0.25)
            ls_step_end = _get_float("LS_step_end", 0.02)

            res[(name, dims)] = {
                "pop_size": pop,
                "mutation_start": mut_start,
                "mutation_end": mut_end,
                "elite_count": elites,
                "stagnation_generations": stag,
                "restart_fraction": restart_frac,
                "mutation_boost_factor": boost,
                "enable_local_search": enable_local_search,
                "local_search_interval": ls_interval,
                "local_search_count": ls_count,
                "local_search_steps": ls_steps,
                "local_search_step_start": ls_step_start,
                "local_search_step_end": ls_step_end,
            }

    return res


@dataclass
class RunResult:
    best_f: float
    best_history: List[float]
    time_sec: float
    reached_tol_gen: int


def _make_bounds(bounds: Any, dims: int):
    if isinstance(bounds, (list, tuple)) and bounds and isinstance(bounds[0], (list, tuple)):
        return list(bounds)
    low, high = bounds
    return [(low, high)] * dims


def run_single(method_key: str,
               prob: Problem,
               seed: int,
               gens: int,
               params_sin: Dict[Tuple[str, int], Dict[str, Any]],
               params_mod: Dict[Tuple[str, int], Dict[str, Any]]) -> RunResult:
    bounds = _make_bounds(prob.bounds, prob.dims)
    key = (prob.name, prob.dims)

    if method_key == "sinusoidal":
        p = params_sin.get(key)
        if p is None:
            raise ValueError(f"Нет параметров для BBO_Sinusoidal на {key}")
        cfg = BBOConfigSin(
            pop_size=p["pop_size"],
            dims=prob.dims,
            bounds=bounds,
            max_generations=gens,
            mutation_rate=p["mutation_rate"],
            elite_count=p["elite_count"],
            random_seed=seed,
        )
        algo = BBO_Sinusoidal(cfg, objective=prob.func)

    elif method_key == "sinusoidal_mod":
        p = params_mod.get(key)
        if p is None:
            raise ValueError(f"Нет параметров для BBO_Sinusoidal_Modified на {key}")
        cfg = BBOConfigSinModified(
            pop_size=p["pop_size"],
            dims=prob.dims,
            bounds=bounds,
            max_generations=gens,
            mutation_start=p["mutation_start"],
            mutation_end=p["mutation_end"],
            elite_count=p["elite_count"],
            stagnation_generations=p["stagnation_generations"],
            restart_fraction=p["restart_fraction"],
            mutation_boost_factor=p["mutation_boost_factor"],
            enable_local_search=p.get("enable_local_search", False),
            local_search_interval=p.get("local_search_interval", 20),
            local_search_count=p.get("local_search_count", 2),
            local_search_steps=p.get("local_search_steps", 20),
            local_search_step_start=p.get("local_search_step_start", 0.25),
            local_search_step_end=p.get("local_search_step_end", 0.02),
            random_seed=seed,
        )
        algo = BBO_Sinusoidal_Modified(cfg, objective=prob.func)
    else:
        raise ValueError(f"Неизвестный метод {method_key}")

    t0 = time.perf_counter()
    res = algo.optimize()
    t1 = time.perf_counter()

    best_f = float(res.get("best_f", math.inf))
    hist = [float(x) for x in res.get("history_best_f", [])]

    goal = prob.f_star + prob.tol
    reached_gen = -1
    for i, v in enumerate(hist):
        if v <= goal:
            reached_gen = i
            break

    return RunResult(
        best_f=best_f,
        best_history=hist,
        time_sec=t1 - t0,
        reached_tol_gen=reached_gen,
    )


def summarize_runs(runs: List[RunResult], f_star: float, tol: float) -> Dict[str, Any]:
    bests = [r.best_f for r in runs]
    times = [r.time_sec for r in runs]
    reaches = [r.reached_tol_gen for r in runs if r.reached_tol_gen >= 0]

    success = sum(1 for r in runs if r.best_f <= f_star + tol)
    success_rate = success / len(runs) if runs else 0.0

    def safe(fn, arr, default=float("nan")):
        try:
            return fn(arr)
        except Exception:
            return default

    return {
        "mean_best": safe(stats.mean, bests),
        "median_best": safe(stats.median, bests),
        "std_best": safe(stats.pstdev, bests),
        "min_best": min(bests) if bests else float("nan"),
        "time_mean": safe(stats.mean, times),
        "time_median": safe(stats.median, times),
        "success_rate": success_rate,
        "reached_gen_median": safe(stats.median, reaches, default=-1),
        "reached_gen_mean": safe(stats.mean, reaches, default=-1),
    }


def plot_convergence(prob: Problem,
                     methods: List[str],
                     per_method_runs: Dict[str, List[RunResult]],
                     outdir: str) -> None:
    plt.figure()
    for m in methods:
        runs = per_method_runs.get(m, [])
        if not runs:
            continue
        histories = [r.best_history for r in runs if r.best_history]
        if not histories:
            continue
        min_len = min(len(h) for h in histories)
        arr = np.array([h[:min_len] for h in histories], dtype=float)
        median = np.median(arr, axis=0)
        y = np.maximum(1e-16, np.abs(median - prob.f_star))
        x = np.arange(min_len)
        plt.semilogy(x, y, label=m)
    plt.xlabel("Поколение")
    plt.ylabel("|f_best - f*|")
    plt.title(f"{prob.name}, d={prob.dims}")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    fname = f"{prob.key}_sinusoidal_convergence.png"
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, fname), dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Сравнение BBO_Sinusoidal и BBO_Sinusoidal_Modified.")
    parser.add_argument("--runs", type=int, default=10, help="число повторов на задачу и метод")
    parser.add_argument("--gens", type=int, default=200, help="число поколений (если не задан --fevals)")
    parser.add_argument("--fevals", type=int, default=0,
                        help="общий бюджет оценок функции на задачу и метод; имеет приоритет над --gens")
    parser.add_argument("--outdir", type=str, default="results_bbo_sinusoidal_compare",
                        help="папка для сохранения результатов")
    parser.add_argument("--seed", type=int, default=42, help="базовый seed")
    parser.add_argument(
        "--sinusoidal_params",
        type=str,
        default=None,
        help="путь к bbo_sinusoidal_best_params.txt (по умолчанию results_bbo_sinusoidal/...)",
    )
    parser.add_argument(
        "--modified_params",
        type=str,
        default=None,
        help="путь к bbo_sinusoidal_modified_best_params.txt (по умолчанию results_bbo_sinusoidal_modified/...)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="число процессов для параллельного запуска (1 = без параллелизма)",
    )
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    if args.sinusoidal_params is None:
        args.sinusoidal_params = os.path.join(base_dir, "results_bbo_sinusoidal", "bbo_sinusoidal_best_params.txt")
    if args.modified_params is None:
        args.modified_params = os.path.join(
            base_dir, "results_bbo_sinusoidal_modified", "bbo_sinusoidal_modified_best_params.txt"
        )

    params_sin = load_best_params_sinusoidal(args.sinusoidal_params)
    params_mod = load_best_params_sinusoidal_modified(args.modified_params)

    os.makedirs(args.outdir, exist_ok=True)

    problems = default_problems()
    methods = ["sinusoidal", "sinusoidal_mod"]

    all_summary: Dict[str, Any] = {}

    for prob in problems:
        print(f"=== Problem {prob.name} d={prob.dims} ===")

        per_method_runs: Dict[str, List[RunResult]] = {m: [] for m in methods}

        for method in methods:
            key = (prob.name, prob.dims)
            if method == "sinusoidal":
                p = params_sin.get(key)
            else:
                p = params_mod.get(key)
            if p is None:
                print(f"  [warn] нет параметров для {method} на {key}, пропуск")
                continue

            if args.fevals and args.fevals > 0:
                size = p["pop_size"]
                eff_gens = gens_from_budget(size, args.fevals)
                if eff_gens is None:
                    eff_gens = args.gens
            else:
                eff_gens = args.gens

            print(f"  Method {method}, gens={eff_gens}, pop={p['pop_size']}")

            if args.workers <= 1:
                for r in range(args.runs):
                    seed = args.seed + 1000 * r + (0 if method == "sinusoidal" else 50000)
                    res = run_single(method, prob, seed, eff_gens, params_sin, params_mod)
                    per_method_runs[method].append(res)
            else:
                futures = []
                with ProcessPoolExecutor(max_workers=args.workers) as ex:
                    for r in range(args.runs):
                        seed = args.seed + 1000 * r + (0 if method == "sinusoidal" else 50000)
                        fut = ex.submit(
                            run_single,
                            method,
                            prob,
                            seed,
                            eff_gens,
                            params_sin,
                            params_mod,
                        )
                        futures.append(fut)
                    for fut in as_completed(futures):
                        per_method_runs[method].append(fut.result())

        key = prob.key
        all_summary[key] = {}
        for method in methods:
            runs = per_method_runs.get(method, [])
            if not runs:
                continue
            summ = summarize_runs(runs, prob.f_star, prob.tol)
            all_summary[key][method] = summ

        csv_path = os.path.join(args.outdir, f"{key}_bests_sinusoidal_vs_mod.csv")
        with open(csv_path, "w", encoding="utf-8") as f:
            header = ["method"] + [f"run{i}" for i in range(args.runs)]
            f.write(",".join(header) + "\n")
            for m in methods:
                runs = per_method_runs.get(m, [])
                if not runs:
                    continue
                row = [m] + [f"{x.best_f:.6e}" for x in runs]
                f.write(",".join(row) + "\n")

        plot_convergence(prob, methods, per_method_runs, args.outdir)

    json_path = os.path.join(args.outdir, "summary_bbo_sinusoidal_vs_modified.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_summary, f, ensure_ascii=False, indent=2)

    print("\n=== SUMMARY ===")
    for key, methods_dict in all_summary.items():
        print(key)
        for m, summ in methods_dict.items():
            print(
                f"  {m}: mean_best={summ['mean_best']:.3e}, "
                f"time_med={summ['time_median']:.3f}s, "
                f"success={summ['success_rate']:.2f}"
            )


if __name__ == "__main__":
    main()