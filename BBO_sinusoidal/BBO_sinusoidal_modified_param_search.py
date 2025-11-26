"""
Поиск хороших параметров для BBO_Sinusoidal_Modified на наборе тестовых функций.

Используется случайный поиск по гиперпараметрам (random search) с параллелизмом.
Подбираются:
  - pop_size
  - mutation_start / mutation_end
  - elite_count
  - stagnation_generations
  - restart_fraction
  - mutation_boost_factor
  - параметры локального поиска (enable_local_search всегда True здесь):
      * local_search_interval
      * local_search_count
      * local_search_steps
      * local_search_step_start
      * local_search_step_end

Результаты:
  - CSV с полными результатами
  - текстовый файл с лучшими конфигурациями по каждой задаче
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple, Dict, Any

import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

from test_functions import sphere, rastrigin, ackley, bukin6

try:
    from BBO_sinusoidal_modified import BBOConfigSinModified, BBO_Sinusoidal_Modified
except ImportError:
    from BBO_sinusoidal.BBO_sinusoidal_modified import BBOConfigSinModified, BBO_Sinusoidal_Modified


@dataclass
class Problem:
    name: str
    dims: int
    func: Callable[[np.ndarray], np.ndarray]
    bounds: Sequence[Tuple[float, float]]

    @property
    def id(self) -> str:
        return f"{self.name}_d{self.dims}"


def make_problems(fast: bool = False) -> List[Problem]:
    problems: List[Problem] = []

    dims_list = [10] if fast else [2, 10, 30, 50]

    for d in dims_list:
        problems.append(Problem("Sphere", d, sphere, [(-5.12, 5.12)] * d))

    for d in dims_list:
        problems.append(Problem("Rastrigin", d, rastrigin, [(-5.12, 5.12)] * d))

    for d in dims_list:
        problems.append(Problem("Ackley", d, ackley, [(-32.768, 32.768)] * d))

    problems.append(Problem("Bukin6", 2, bukin6, [(-15.0, -5.0), (-3.0, 3.0)]))

    return problems


@dataclass
class ConfigResult:
    problem_id: str
    pop_size: int
    mutation_start: float
    mutation_end: float
    elite_count: int
    stagnation_generations: int
    restart_fraction: float
    mutation_boost_factor: float
    enable_local_search: bool
    local_search_interval: int
    local_search_count: int
    local_search_steps: int
    local_search_step_start: float
    local_search_step_end: float
    max_generations: int
    runs: int
    mean_best: float
    std_best: float
    median_best: float
    min_best: float
    max_best: float
    mean_time_sec: float


def sample_params_for_problem(prob: Problem, rng: np.random.Generator) -> Dict[str, Any]:
    d = prob.dims

    if d <= 2:
        pop_min, pop_max = 30, 80
    elif d <= 10:
        pop_min, pop_max = 40, 100
    else:
        pop_min, pop_max = 60, 140

    pop_size = int(rng.integers(pop_min, pop_max + 1))
    pop_size = max(4, pop_size // 2 * 2)

    log_ms = rng.uniform(np.log10(0.02), np.log10(0.3))
    mutation_start = float(10 ** log_ms)

    log_me = rng.uniform(np.log10(0.001), np.log10(0.02))
    mutation_end = float(10 ** log_me)
    mutation_end = min(mutation_end, mutation_start * 0.7)

    elite_count = int(rng.integers(1, min(6, pop_size // 4) + 1))

    stagnation_generations = int(rng.integers(10, 61))

    restart_fraction = float(rng.uniform(0.2, 0.7))

    mutation_boost_factor = float(rng.uniform(2.0, 6.0))

    enable_local_search = True

    if d <= 10:
        ls_interval = int(rng.integers(5, 21))
        ls_count = int(rng.integers(1, min(5, pop_size // 8) + 1))
        ls_steps = int(rng.integers(10, 41))
        ls_start = float(rng.uniform(0.15, 0.5))
        ls_end = float(rng.uniform(0.01, min(0.2, ls_start * 0.5)))
    else:
        ls_interval = int(rng.integers(10, 31))
        ls_count = int(rng.integers(1, min(4, pop_size // 10) + 1))
        ls_steps = int(rng.integers(5, 31))
        ls_start = float(rng.uniform(0.1, 0.35))
        ls_end = float(rng.uniform(0.005, min(0.15, ls_start * 0.5)))

    return dict(
        pop_size=pop_size,
        mutation_start=mutation_start,
        mutation_end=mutation_end,
        elite_count=elite_count,
        stagnation_generations=stagnation_generations,
        restart_fraction=restart_fraction,
        mutation_boost_factor=mutation_boost_factor,
        enable_local_search=enable_local_search,
        local_search_interval=ls_interval,
        local_search_count=ls_count,
        local_search_steps=ls_steps,
        local_search_step_start=ls_start,
        local_search_step_end=ls_end,
    )


def _evaluate_config_for_problem(args) -> ConfigResult:
    (
        prob,
        max_generations,
        runs,
        base_seed,
        param_dict,
    ) = args

    best_values: List[float] = []
    times: List[float] = []

    for run_idx in range(runs):
        seed = base_seed + run_idx

        cfg = BBOConfigSinModified(
            pop_size=param_dict["pop_size"],
            dims=prob.dims,
            bounds=prob.bounds,
            max_generations=max_generations,
            mutation_start=param_dict["mutation_start"],
            mutation_end=param_dict["mutation_end"],
            elite_count=param_dict["elite_count"],
            stagnation_generations=param_dict["stagnation_generations"],
            restart_fraction=param_dict["restart_fraction"],
            mutation_boost_factor=param_dict["mutation_boost_factor"],
            enable_local_search=param_dict["enable_local_search"],
            local_search_interval=param_dict["local_search_interval"],
            local_search_count=param_dict["local_search_count"],
            local_search_steps=param_dict["local_search_steps"],
            local_search_step_start=param_dict["local_search_step_start"],
            local_search_step_end=param_dict["local_search_step_end"],
            random_seed=seed,
        )

        algo = BBO_Sinusoidal_Modified(cfg, objective=prob.func)

        t0 = time.perf_counter()
        res = algo.optimize()
        t1 = time.perf_counter()

        best_f = float(res.get("best_f"))
        best_values.append(best_f)
        times.append(t1 - t0)

    best_values_arr = np.array(best_values, dtype=float)
    times_arr = np.array(times, dtype=float)

    return ConfigResult(
        problem_id=prob.id,
        pop_size=param_dict["pop_size"],
        mutation_start=param_dict["mutation_start"],
        mutation_end=param_dict["mutation_end"],
        elite_count=param_dict["elite_count"],
        stagnation_generations=param_dict["stagnation_generations"],
        restart_fraction=param_dict["restart_fraction"],
        mutation_boost_factor=param_dict["mutation_boost_factor"],
        enable_local_search=param_dict["enable_local_search"],
        local_search_interval=param_dict["local_search_interval"],
        local_search_count=param_dict["local_search_count"],
        local_search_steps=param_dict["local_search_steps"],
        local_search_step_start=param_dict["local_search_step_start"],
        local_search_step_end=param_dict["local_search_step_end"],
        max_generations=max_generations,
        runs=runs,
        mean_best=float(best_values_arr.mean()),
        std_best=float(best_values_arr.std(ddof=1)) if runs > 1 else 0.0,
        median_best=float(np.median(best_values_arr)),
        min_best=float(best_values_arr.min()),
        max_best=float(best_values_arr.max()),
        mean_time_sec=float(times_arr.mean()),
    )


def choose_best_configs(results: List[ConfigResult]) -> List[ConfigResult]:
    best_by_problem: Dict[str, ConfigResult] = {}
    for res in results:
        key = res.problem_id
        current = best_by_problem.get(key)
        if current is None:
            best_by_problem[key] = res
        else:
            if res.mean_best < current.mean_best - 1e-12:
                best_by_problem[key] = res
            elif abs(res.mean_best - current.mean_best) <= 1e-12 and res.mean_time_sec < current.mean_time_sec:
                best_by_problem[key] = res
    return list(best_by_problem.values())


def save_results_csv(results: List[ConfigResult], csv_path: str) -> None:
    fieldnames = [
        "problem_id",
        "pop_size",
        "mutation_start",
        "mutation_end",
        "elite_count",
        "stagnation_generations",
        "restart_fraction",
        "mutation_boost_factor",
        "enable_local_search",
        "local_search_interval",
        "local_search_count",
        "local_search_steps",
        "local_search_step_start",
        "local_search_step_end",
        "max_generations",
        "runs",
        "mean_best",
        "std_best",
        "median_best",
        "min_best",
        "max_best",
        "mean_time_sec",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({
                "problem_id": r.problem_id,
                "pop_size": r.pop_size,
                "mutation_start": r.mutation_start,
                "mutation_end": r.mutation_end,
                "elite_count": r.elite_count,
                "stagnation_generations": r.stagnation_generations,
                "restart_fraction": r.restart_fraction,
                "mutation_boost_factor": r.mutation_boost_factor,
                "enable_local_search": r.enable_local_search,
                "local_search_interval": r.local_search_interval,
                "local_search_count": r.local_search_count,
                "local_search_steps": r.local_search_steps,
                "local_search_step_start": r.local_search_step_start,
                "local_search_step_end": r.local_search_step_end,
                "max_generations": r.max_generations,
                "runs": r.runs,
                "mean_best": r.mean_best,
                "std_best": r.std_best,
                "median_best": r.median_best,
                "min_best": r.min_best,
                "max_best": r.max_best,
                "mean_time_sec": r.mean_time_sec,
            })


def main():
    parser = argparse.ArgumentParser(
        description="Поиск параметров для BBO_Sinusoidal_Modified на тестовых функциях."
    )
    parser.add_argument("--runs", type=int, default=8, help="Количество запусков для каждой конфигурации")
    parser.add_argument("--gens", type=int, default=200, help="Число поколений (max_generations)")
    parser.add_argument("--outdir", type=str, default="results_bbo_sinusoidal_modified",
                        help="Папка для сохранения CSV")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Базовый random_seed (к нему добавляется номер прогона)",
    )
    parser.add_argument(
        "--configs",
        type=int,
        default=40,
        help="Число случайных конфигураций гиперпараметров на задачу",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Число процессов для параллельного запуска (1 = без параллелизма)",
    )
    parser.add_argument(
        "--bestfile",
        type=str,
        default="bbo_sinusoidal_modified_best_params.txt",
        help="Имя текстового файла для сохранения лучших конфигураций (относительно --outdir)",
    )
    args = parser.parse_args()

    fast = bool(int(os.environ.get("FAST_TEST", "0")))
    if fast:
        args.configs = min(args.configs, 10)
        args.runs = min(args.runs, 3)

    os.makedirs(args.outdir, exist_ok=True)

    problems = make_problems(fast=fast)
    all_results: List[ConfigResult] = []

    for prob in problems:
        print(f"\n--- Problem {prob.id} ---")
        rng = np.random.default_rng(args.seed + hash(prob.id) % 10000)

        param_dicts = [sample_params_for_problem(prob, rng) for _ in range(args.configs)]

        tasks = []
        for pd in param_dicts:
            tasks.append((prob, args.gens, args.runs, args.seed, pd))

        prob_results: List[ConfigResult] = []

        if args.workers <= 1:
            for i, t in enumerate(tasks, start=1):
                print(f"  [{i}/{len(tasks)}] evaluating config...", flush=True)
                res = _evaluate_config_for_problem(t)
                prob_results.append(res)
        else:
            print(f"  Используем параллелизм: workers={args.workers}")
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futures = {}
                for i, t in enumerate(tasks, start=1):
                    fut = ex.submit(_evaluate_config_for_problem, t)
                    futures[fut] = i
                for fut in as_completed(futures):
                    i = futures[fut]
                    res = fut.result()
                    prob_results.append(res)
                    print(f"  [{i}/{len(tasks)}] готово", flush=True)

        all_results.extend(prob_results)

    csv_path = os.path.join(args.outdir, "bbo_sinusoidal_modified_param_search.csv")
    save_results_csv(all_results, csv_path)
    print(f"\nВсе результаты сохранены в: {csv_path}")

    best_configs = choose_best_configs(all_results)
    best_path = os.path.join(args.outdir, args.bestfile)
    with open(best_path, "w", encoding="utf-8") as f:
        f.write("=== Лучшие конфигурации для BBO_Sinusoidal_Modified (по mean_best) ===\n")
        for cfg in sorted(best_configs, key=lambda c: c.problem_id):
            line = (
                f"{cfg.problem_id:15s} | "
                f"pop={cfg.pop_size:3d}, "
                f"mut_start={cfg.mutation_start:.4f}, "
                f"mut_end={cfg.mutation_end:.4f}, "
                f"elites={cfg.elite_count:2d}, "
                f"stag={cfg.stagnation_generations:3d}, "
                f"restart_frac={cfg.restart_fraction:.2f}, "
                f"boost={cfg.mutation_boost_factor:.2f}, "
                f"LS={'on' if cfg.enable_local_search else 'off'}, "
                f"LS_int={cfg.local_search_interval:2d}, "
                f"LS_cnt={cfg.local_search_count:2d}, "
                f"LS_steps={cfg.local_search_steps:2d}, "
                f"LS_step_start={cfg.local_search_step_start:.3f}, "
                f"LS_step_end={cfg.local_search_step_end:.3f}, "
                f"gens={cfg.max_generations:4d} | "
                f"mean_best={cfg.mean_best:.3e}, "
                f"median_best={cfg.median_best:.3e}, "
                f"time={cfg.mean_time_sec:.3f} s\n"
            )
            f.write(line)

    print(f"\nЛучшие конфигурации сохранены в: {best_path}")


if __name__ == "__main__":
    main()