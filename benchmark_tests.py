"""
Набор тестов и бенчмарков для сравнения 4 методов оптимизации:
- Классический BBO на основе частичной иммиграции
- BBO с синусоидальной миграцией
- BBO со смешанной миграцией
- Метод роя частиц PSO

Цели тестов:
- Сравнить точность (лучшее найденное значение)
- Оценить скорость сходимости (поколение достижения целевой точности)
- Стабильность (распределение по запускам, доля успешных запусков)
- Время работы

Дополнительно:
- Равный бюджет оценок функции (--fevals) как альтернатива фиксированным поколениям
- Порог pso90: поколение, когда метод достигает уровня 110% от медианного лучшего значения PSO
"""
from __future__ import annotations
import argparse
import json
import math
import os
import statistics as stats
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Any

import numpy as np
import matplotlib.pyplot as plt

from test_functions import sphere, rastrigin, ackley, bukin6
from BBO_classic.BBO_classic import BBOConfig as BBOConfigClassic, ClassicBBO
from BBO_sinusoidal.BBO_sinusoidal import BBOConfig as BBOConfigSin, BBO_Sinusoidal
from BBO_mixed.BBO_mixed import BBOConfig as BBOConfigMixed, BBO_Mixed
from PSO.PSO import PSOConfig, PSO


def gens_from_budget(pop_or_swarm_size: int, budget: int) -> int | None:
    if budget is None or budget <= 0:
        return None
    g = max(1, budget // pop_or_swarm_size - 1)
    return int(g)


@dataclass
class Problem:
    name: str
    func: Callable[[np.ndarray], np.ndarray]
    dims: int
    bounds: Any
    f_star: float
    tol: float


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


@dataclass
class RunResult:
    best_f: float
    best_history: List[float]
    time_sec: float
    reached_tol_gen: int
    reached_pso90_gen: int


BEST_BBO_CLASSIC_PARAMS = {
    ("Sphere", 2): (80, 0.0200, 2),
    ("Sphere", 10): (80, 0.0200, 1),
    ("Sphere", 30): (80, 0.0100, 3),
    ("Sphere", 50): (80, 0.0050, 1),
    ("Rastrigin", 2): (80, 0.0200, 3),
    ("Rastrigin", 10): (80, 0.0200, 2),
    ("Rastrigin", 30): (80, 0.0100, 3),
    ("Rastrigin", 50): (80, 0.0100, 3),
    ("Ackley", 2): (80, 0.0200, 2),
    ("Ackley", 10): (80, 0.0200, 1),
    ("Ackley", 30): (80, 0.0100, 2),
    ("Ackley", 50): (80, 0.0100, 3),
    ("Bukin6", 2): (80, 0.0200, 3),
}

BEST_BBO_SINUS_PARAMS = {
    ("Sphere", 2): (80, 0.0200, 1),
    ("Sphere", 10): (80, 0.0200, 2),
    ("Sphere", 30): (80, 0.0200, 3),
    ("Sphere", 50): (80, 0.0100, 3),
    ("Rastrigin", 2): (80, 0.0200, 1),
    ("Rastrigin", 10): (80, 0.0200, 2),
    ("Rastrigin", 30): (80, 0.0200, 2),
    ("Rastrigin", 50): (80, 0.0100, 3),
    ("Ackley", 2): (80, 0.0200, 1),
    ("Ackley", 10): (80, 0.0200, 2),
    ("Ackley", 30): (80, 0.0100, 1),
    ("Ackley", 50): (80, 0.0100, 2),
    ("Bukin6", 2): (80, 0.0200, 1),
}

BEST_BBO_MIXED_PARAMS = {
    ("Sphere", 2): (80, 0.0200, 1, 0.00),
    ("Sphere", 10): (80, 0.0200, 2, 0.50),
    ("Sphere", 30): (80, 0.0200, 3, 0.00),
    ("Sphere", 50): (80, 0.0100, 3, 0.25),
    ("Rastrigin", 2): (80, 0.0200, 1, 0.75),
    ("Rastrigin", 10): (80, 0.0200, 2, 0.50),
    ("Rastrigin", 30): (80, 0.0200, 2, 0.00),
    ("Rastrigin", 50): (80, 0.0100, 3, 0.00),
    ("Ackley", 2): (80, 0.0200, 1, 0.75),
    ("Ackley", 10): (80, 0.0200, 2, 0.50),
    ("Ackley", 30): (80, 0.0100, 1, 0.25),
    ("Ackley", 50): (80, 0.0100, 2, 0.00),
    ("Bukin6", 2): (80, 0.0200, 3, 1.00),
}

BEST_PSO_PARAMS = {
    ("Sphere", 2): (30, 1.50, 2.50, 0.30),
    ("Sphere", 10): (30, 1.50, 1.50, 0.30),
    ("Sphere", 30): (80, 2.00, 1.50, 0.10),
    ("Sphere", 50): (80, 2.00, 1.50, 0.10),
    ("Rastrigin", 2): (50, 2.50, 1.50, 0.20),
    ("Rastrigin", 10): (80, 2.50, 1.50, 0.20),
    ("Rastrigin", 30): (80, 2.00, 1.50, 0.10),
    ("Rastrigin", 50): (80, 1.50, 2.00, 0.10),
    ("Ackley", 2): (50, 1.50, 1.50, 0.10),
    ("Ackley", 10): (80, 1.50, 1.50, 0.10),
    ("Ackley", 30): (80, 2.00, 1.50, 0.10),
    ("Ackley", 50): (80, 2.00, 1.50, 0.10),
    ("Bukin6", 2): (50, 1.50, 2.00, 0.10),
}


def run_single(method_key: str, prob: Problem, seed: int,
               gens: int, size: int, mutation: float, elites: int, mix_alpha: float,
               pso_c1: float | None = None,
               pso_c2: float | None = None,
               pso_vmax_frac: float | None = None) -> RunResult:
    if isinstance(prob.bounds, (list, tuple)) and prob.bounds and isinstance(prob.bounds[0], (list, tuple)):
        bounds = list(prob.bounds)
    else:
        low, high = prob.bounds
        bounds = [(low, high)] * prob.dims

    t0 = time.perf_counter()

    if method_key == "classic":
        cfg = BBOConfigClassic(pop_size=size, dims=prob.dims, bounds=bounds,
                               max_generations=gens, mutation_rate=mutation, elite_count=elites,
                               random_seed=seed)
        algo = ClassicBBO(cfg, objective=prob.func)
    elif method_key == "sinusoidal":
        cfg = BBOConfigSin(pop_size=size, dims=prob.dims, bounds=bounds,
                           max_generations=gens, mutation_rate=mutation, elite_count=elites,
                           random_seed=seed)
        algo = BBO_Sinusoidal(cfg, objective=prob.func)
    elif method_key == "mixed":
        cfg = BBOConfigMixed(pop_size=size, dims=prob.dims, bounds=bounds,
                             max_generations=gens, mutation_rate=mutation, elite_count=elites,
                             random_seed=seed, mix_alpha=mix_alpha)
        algo = BBO_Mixed(cfg, objective=prob.func)
    elif method_key == "pso":
        c1 = pso_c1 if pso_c1 is not None else 2.0
        c2 = pso_c2 if pso_c2 is not None else 2.0
        vmax_frac = pso_vmax_frac if pso_vmax_frac is not None else 0.2
        cfg = PSOConfig(
            swarm_size=size,
            dims=prob.dims,
            bounds=bounds,
            max_generations=gens,
            c1=c1,
            c2=c2,
            vmax_frac=vmax_frac,
            random_seed=seed,
        )
        algo = PSO(cfg, objective=prob.func)
    else:
        raise ValueError(f"Неизвестный метод {method_key}")

    res = algo.optimize()
    t1 = time.perf_counter()

    best_f = float(res["best_f"]) if "best_f" in res else float(np.min(res.get("final_fitness", [math.inf])))
    hist = [float(x) for x in res.get("history_best_f", [])]

    goal = prob.f_star + prob.tol
    reached_gen = -1
    for i, v in enumerate(hist):
        if v <= goal:
            reached_gen = i
            break

    return RunResult(best_f=best_f, best_history=hist, time_sec=(t1 - t0), reached_tol_gen=reached_gen,
                     reached_pso90_gen=-1)


def summarize_runs(runs: List[RunResult], f_star: float, tol: float) -> Dict[str, Any]:
    bests = [r.best_f for r in runs]
    times = [r.time_sec for r in runs]
    reaches = [r.reached_tol_gen for r in runs if r.reached_tol_gen >= 0]

    success = sum(1 for r in runs if r.best_f <= f_star + tol)
    success_rate = success / len(runs) if runs else 0.0

    def safe_stat(fn, arr, default=float("nan")):
        try:
            return fn(arr)
        except Exception:
            return default

    return {
        "mean_best": safe_stat(stats.mean, bests),
        "median_best": safe_stat(stats.median, bests),
        "std_best": safe_stat(stats.pstdev, bests),
        "min_best": min(bests) if bests else float("nan"),
        "time_mean": safe_stat(stats.mean, times),
        "time_median": safe_stat(stats.median, times),
        "success_rate": success_rate,
        "reached_gen_median": safe_stat(stats.median, reaches, default=-1),
        "reached_gen_mean": safe_stat(stats.mean, reaches, default=-1),
    }


def summarize_to_pso90(runs: List[RunResult]) -> Dict[str, Any]:
    reaches = [r.reached_pso90_gen for r in runs if r.reached_pso90_gen >= 0]
    if not reaches:
        return {"reached_pso90_rate": 0.0, "reached_pso90_gen_median": -1, "reached_pso90_gen_mean": -1}
    return {
        "reached_pso90_rate": len(reaches) / len(runs),
        "reached_pso90_gen_median": float(np.median(reaches)),
        "reached_pso90_gen_mean": float(np.mean(reaches)),
    }


def aggregate_history(runs: List[RunResult], max_len: int) -> Dict[str, np.ndarray]:
    arr = np.zeros((len(runs), max_len), dtype=float)
    for i, r in enumerate(runs):
        h = r.best_history
        if not h:
            arr[i, :] = np.nan
            continue
        L = min(len(h), max_len)
        arr[i, :L] = h[:L]
        if L < max_len:
            arr[i, L:] = h[L - 1]
    median = np.nanmedian(arr, axis=0)
    q1 = np.nanpercentile(arr, 25, axis=0)
    q3 = np.nanpercentile(arr, 75, axis=0)
    return {"median": median, "q1": q1, "q3": q3}


def plot_convergence(plot_path: str, title: str, histories: Dict[str, List[RunResult]], gens: int, f_star: float):
    plt.figure(figsize=(9, 6))
    for method, runs in histories.items():
        agg = aggregate_history(runs, gens + 1)
        med = agg["median"]
        q1 = agg["q1"]
        q3 = agg["q3"]

        y = np.clip(med - f_star, 1e-16, None)
        plt.plot(range(len(med)), np.log10(y), label=method)
        y1 = np.clip(q1 - f_star, 1e-16, None)
        y3 = np.clip(q3 - f_star, 1e-16, None)
        plt.fill_between(range(len(med)), np.log10(y1), np.log10(y3), alpha=0.15)
    plt.xlabel("generation")
    plt.ylabel("log10(best_f - f_star)")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Бенчмарк BBO и PSO")
    parser.add_argument("--runs", type=int, default=10, help="число повторов")
    parser.add_argument("--gens", type=int, default=200, help="число поколений/итераций")
    parser.add_argument("--fevals", type=int, default=0,
                        help="общий бюджет оценок функции на задачу и метод; имеет приоритет над --gens")
    parser.add_argument("--size", type=int, default=50, help="размер популяции/роя")
    parser.add_argument("--mutation", type=float, default=0.01, help="вероятность мутации для BBO")
    parser.add_argument("--elites", type=int, default=2, help="число элитных особей для BBO")
    parser.add_argument("--mix_alpha", type=float, default=0.5, help="доля линейной миграции в смешанной BBO")
    parser.add_argument("--outdir", type=str, default="results", help="папка для сохранения результатов")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    problems = default_problems()
    methods = ["classic", "sinusoidal", "mixed", "pso"]

    all_summary: Dict[str, Any] = {}

    for prob in problems:
        print(f"=== Problem {prob.name} d={prob.dims} ===")

        per_method_runs: Dict[str, List[RunResult]] = {m: [] for m in methods}

        for method in methods:
            key_pd = (prob.name, prob.dims)

            size = args.size
            mutation = args.mutation
            elites = args.elites
            mix_alpha = args.mix_alpha
            pso_c1 = None
            pso_c2 = None
            pso_vmax_frac = None

            if method == "classic":
                params = BEST_BBO_CLASSIC_PARAMS.get(key_pd)
                if params is not None:
                    size, mutation, elites = params
            elif method == "sinusoidal":
                params = BEST_BBO_SINUS_PARAMS.get(key_pd)
                if params is not None:
                    size, mutation, elites = params
            elif method == "mixed":
                params = BEST_BBO_MIXED_PARAMS.get(key_pd)
                if params is not None:
                    size, mutation, elites, mix_alpha = params
            elif method == "pso":
                params = BEST_PSO_PARAMS.get(key_pd)
                if params is not None:
                    size, pso_c1, pso_c2, pso_vmax_frac = params

            eff_gens = args.gens
            if args.fevals and args.fevals > 0:
                g = gens_from_budget(size, args.fevals)
                if g is not None:
                    eff_gens = g

            for r in range(args.runs):
                seed = 1000 * r + hash((prob.name, prob.dims, method)) % 1000
                res = run_single(
                    method,
                    prob,
                    seed,
                    eff_gens,
                    size,
                    mutation,
                    elites,
                    mix_alpha,
                    pso_c1,
                    pso_c2,
                    pso_vmax_frac,
                )
                per_method_runs[method].append(res)

        pso_bests = [r.best_f for r in per_method_runs.get("pso", [])]
        if pso_bests:
            pso_median_best = float(np.median(pso_bests))
            pso90_target = prob.f_star + 1.1 * (pso_median_best - prob.f_star)
            for m in methods:
                for r in per_method_runs[m]:
                    if r.best_history:
                        r.reached_pso90_gen = -1
                        for i, v in enumerate(r.best_history):
                            if v <= pso90_target:
                                r.reached_pso90_gen = i
                                break

        key = f"{prob.name}_d{prob.dims}"
        all_summary[key] = {}
        for method in methods:
            summ_base = summarize_runs(per_method_runs[method], prob.f_star, prob.tol)
            summ_pso = summarize_to_pso90(per_method_runs[method])
            s = {**summ_base, **summ_pso}
            all_summary[key][method] = s

        csv_path = os.path.join(args.outdir, f"{key}_bests.csv")
        with open(csv_path, "w", encoding="utf-8") as f:
            header = ["method"] + [f"run{i}" for i in range(args.runs)]
            f.write(",".join(header) + "\n")
            for m in methods:
                row = [m] + [f"{x.best_f:.6e}" for x in per_method_runs[m]]
                f.write(",".join(row) + "\n")

        csv_pso_path = os.path.join(args.outdir, f"{key}_pso90.csv")
        with open(csv_pso_path, "w", encoding="utf-8") as f:
            header = ["method"] + [f"run{i}" for i in range(args.runs)]
            f.write(",".join(header) + "\n")
            for m in methods:
                row = [m] + [str(r.reached_pso90_gen if r.reached_pso90_gen is not None else -1) for r in
                             per_method_runs[m]]
                f.write(",".join(row) + "\n")

        plot_path = os.path.join(args.outdir, f"{key}_convergence.png")
        plot_convergence(plot_path, f"{prob.name} d={prob.dims}", per_method_runs, eff_gens, prob.f_star)

    json_path = os.path.join(args.outdir, "summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_summary, f, ensure_ascii=False, indent=2)

    print("\n=== SUMMARY ===")
    for key, methods_dict in all_summary.items():
        print(key)
        for m, summ in methods_dict.items():
            print(
                f"  {m}: mean_best={summ['mean_best']:.3e}, time_med={summ['time_median']:.3f}s, success={summ['success_rate']:.2f}, pso90_rate={summ['reached_pso90_rate']:.2f}")


if __name__ == "__main__":
    main()
