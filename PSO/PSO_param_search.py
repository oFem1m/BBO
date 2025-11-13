"""
Поиск (грубых) оптимальных параметров для метода роя частиц (PSO)
на наборе тестовых функций.

- перебираем сетку параметров (swarm_size, c1, c2, vmax_frac)
- для каждого набора параметров и каждой тестовой задачи запускаем алгоритм несколько раз с разными seed
- считаем среднее лучшее значение целевой функции и время
- сохраняем результаты в CSV и печатаем лучшую конфигурацию для каждой задачи

Примеры запуска:

    python PSO_param_search.py --runs 10 --gens 200 --workers 4

Быстрый тест (уменьшенная сетка параметров и только размерность 10):

    FAST_TEST=1 python PSO_param_search.py --runs 3 --gens 50 --workers 4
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
    from PSO import PSOConfig, PSO
except ImportError:

    from PSO.PSO import PSOConfig, PSO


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
    """Формируем список задач (как в benchmark_tests.default_problems)."""
    problems: List[Problem] = []

    if fast:
        dims_list = [10]
    else:
        dims_list = [2, 10, 30, 50]

    for d in dims_list:
        problems.append(Problem("Sphere", d, sphere, [(-5.12, 5.12)] * d))

    for d in dims_list:
        problems.append(Problem("Rastrigin", d, rastrigin, [(-5.12, 5.12)] * d))

    for d in dims_list:
        problems.append(Problem("Ackley", d, ackley, [(-32.768, 32.768)] * d))

    problems.append(Problem("Bukin6", 2, bukin6, [(-15.0, -5.0), (-3.0, 3.0)]))

    return problems


def get_param_grid(fast: bool = False):
    """
    Возвращает сетку параметров для перебора.

    При fast=True — урезанная сетка для отладки.
    В обычном режиме:
      - swarm_size: 30, 50, 80
      - c1: 1.5, 2.0, 2.5
      - c2: 1.5, 2.0, 2.5
      - vmax_frac: 0.1, 0.2, 0.3
    """
    if fast:
        swarm_sizes = [30]
        c1_values = [1.5, 2.0]
        c2_values = [1.5, 2.0]
        vmax_fracs = [0.1, 0.2]
    else:
        swarm_sizes = [30, 50, 80]
        c1_values = [1.5, 2.0, 2.5]
        c2_values = [1.5, 2.0, 2.5]
        vmax_fracs = [0.1, 0.2, 0.3]

    return swarm_sizes, c1_values, c2_values, vmax_fracs


@dataclass
class ConfigResult:
    problem_id: str
    swarm_size: int
    c1: float
    c2: float
    vmax_frac: float
    max_generations: int
    runs: int
    mean_best: float
    std_best: float
    median_best: float
    min_best: float
    max_best: float
    mean_time_sec: float


def _evaluate_config_for_problem(args) -> ConfigResult:
    """
    Запуск PSO для одной задачи и одного набора параметров.

    Отдельная функция нужна, чтобы её можно было передавать в ProcessPoolExecutor.
    """
    (
        prob,
        max_generations,
        runs,
        base_seed,
        swarm_size,
        c1,
        c2,
        vmax_frac,
    ) = args

    best_values: List[float] = []
    times: List[float] = []

    for run_idx in range(runs):
        seed = base_seed + run_idx
        cfg = PSOConfig(
            swarm_size=swarm_size,
            dims=prob.dims,
            bounds=prob.bounds,
            max_generations=max_generations,
            w_start=0.9,
            w_end=0.4,
            c1=c1,
            c2=c2,
            vmax_frac=vmax_frac,
            random_seed=seed,
        )

        algo = PSO(cfg, objective=prob.func)

        t0 = time.perf_counter()
        res: Dict[str, Any] = algo.optimize()
        t1 = time.perf_counter()

        best_f = float(res.get("best_f"))
        best_values.append(best_f)
        times.append(t1 - t0)

    best_values_arr = np.array(best_values, dtype=float)
    times_arr = np.array(times, dtype=float)

    return ConfigResult(
        problem_id=prob.id,
        swarm_size=swarm_size,
        c1=c1,
        c2=c2,
        vmax_frac=vmax_frac,
        max_generations=max_generations,
        runs=runs,
        mean_best=float(best_values_arr.mean()),
        std_best=float(best_values_arr.std(ddof=1)) if runs > 1 else 0.0,
        median_best=float(np.median(best_values_arr)),
        min_best=float(best_values_arr.min()),
        max_best=float(best_values_arr.max()),
        mean_time_sec=float(times_arr.mean()),
    )


def run_experiments_for_problem(
        prob: Problem,
        max_generations: int,
        runs: int,
        base_seed: int,
        fast: bool,
        workers: int = 1,
) -> List[ConfigResult]:
    swarm_sizes, c1_values, c2_values, vmax_fracs = get_param_grid(fast)
    results: List[ConfigResult] = []

    print(f"\n--- Problem {prob.id} ---")

    param_combos: List[Tuple[int, float, float, float]] = []
    for swarm_size in swarm_sizes:
        for c1 in c1_values:
            for c2 in c2_values:
                for vmax_frac in vmax_fracs:
                    param_combos.append((swarm_size, c1, c2, vmax_frac))

    total_combos = len(param_combos)
    print(f"  Всего комбинаций параметров: {total_combos}")

    if workers <= 1:
        combo_index = 0
        for swarm_size, c1, c2, vmax_frac in param_combos:
            combo_index += 1
            print(
                f"  [{combo_index:3d}/{total_combos:3d}] "
                f"swarm={swarm_size:3d}, c1={c1:.2f}, c2={c2:.2f}, vmax_frac={vmax_frac:.2f}",
                flush=True,
            )

            cfg_args = (
                prob,
                max_generations,
                runs,
                base_seed,
                swarm_size,
                c1,
                c2,
                vmax_frac,
            )
            result = _evaluate_config_for_problem(cfg_args)
            results.append(result)

        return results

    print(f"  Используем параллелизм: workers={workers}")

    tasks = []
    for swarm_size, c1, c2, vmax_frac in param_combos:
        args_tuple = (
            prob,
            max_generations,
            runs,
            base_seed,
            swarm_size,
            c1,
            c2,
            vmax_frac,
        )
        tasks.append((args_tuple, (swarm_size, c1, c2, vmax_frac)))

    with ProcessPoolExecutor(max_workers=workers) as executor:
        future_to_params: Dict = {}
        for i, (cfg_args, (swarm_size, c1, c2, vmax_frac)) in enumerate(tasks, start=1):
            future = executor.submit(_evaluate_config_for_problem, cfg_args)
            future_to_params[future] = (i, swarm_size, c1, c2, vmax_frac)

        for future in as_completed(future_to_params):
            idx, swarm_size, c1, c2, vmax_frac = future_to_params[future]
            try:
                result = future.result()
                results.append(result)
                print(
                    f"  [{idx:3d}/{total_combos:3d}] "
                    f"swarm={swarm_size:3d}, c1={c1:.2f}, c2={c2:.2f}, vmax_frac={vmax_frac:.2f}",
                    flush=True,
                )
            except Exception as e:
                print(
                    f"  [ERROR] combo {idx}/{total_combos} "
                    f"swarm={swarm_size}, c1={c1}, c2={c2}, vmax_frac={vmax_frac}: {e}",
                    flush=True,
                )

    return results


def choose_best_configs(results: List[ConfigResult]) -> List[ConfigResult]:
    """Для каждой задачи выбираем конфигурацию с минимальным mean_best.
    При равенстве – берём более быструю (минимум mean_time_sec).
    """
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
        "swarm_size",
        "c1",
        "c2",
        "vmax_frac",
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
                "swarm_size": r.swarm_size,
                "c1": r.c1,
                "c2": r.c2,
                "vmax_frac": r.vmax_frac,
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
        description="Поиск хороших параметров для PSO на тестовых функциях."
    )
    parser.add_argument("--runs", type=int, default=10, help="Количество запусков для каждой конфигурации")
    parser.add_argument("--gens", type=int, default=200, help="Число поколений (max_generations)")
    parser.add_argument("--outdir", type=str, default="results_pso", help="Папка для сохранения CSV")
    parser.add_argument(
        "--bestfile",
        type=str,
        default="pso_best_params.txt",
        help="Имя текстового файла для сохранения лучших конфигураций (относительно --outdir)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Базовый random_seed (к нему добавляется номер прогона)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Число процессов для параллельного запуска (1 = без параллелизма)",
    )
    args = parser.parse_args()

    fast = bool(int(os.environ.get("FAST_TEST", "0")))

    os.makedirs(args.outdir, exist_ok=True)

    problems = make_problems(fast=fast)

    all_results: List[ConfigResult] = []

    for prob in problems:
        prob_results = run_experiments_for_problem(
            prob=prob,
            max_generations=args.gens,
            runs=args.runs,
            base_seed=args.seed,
            fast=fast,
            workers=args.workers,
        )
        all_results.extend(prob_results)

    csv_path = os.path.join(args.outdir, "pso_param_search.csv")
    save_results_csv(all_results, csv_path)

    print(f"\nВсе результаты сохранены в: {csv_path}")

    print("\n=== Лучшие конфигурации по задачам (по mean_best) ===")
    best_configs = choose_best_configs(all_results)
    for cfg in sorted(best_configs, key=lambda c: c.problem_id):
        print(
            f"{cfg.problem_id:15s} | "
            f"swarm={cfg.swarm_size:3d}, "
            f"c1={cfg.c1:.2f}, "
            f"c2={cfg.c2:.2f}, "
            f"vmax_frac={cfg.vmax_frac:.2f}, "
            f"gens={cfg.max_generations:4d} | "
            f"mean_best={cfg.mean_best:.3e}, "
            f"median_best={cfg.median_best:.3e}, "
            f"time={cfg.mean_time_sec:.3f} s"
        )

    best_path = os.path.join(args.outdir, args.bestfile)
    with open(best_path, "w", encoding="utf-8") as f:
        f.write("=== Лучшие конфигурации по задачам (по mean_best) ===\n")
        for cfg in sorted(best_configs, key=lambda c: c.problem_id):
            line = (
                f"{cfg.problem_id:15s} | "
                f"swarm={cfg.swarm_size:3d}, "
                f"c1={cfg.c1:.2f}, "
                f"c2={cfg.c2:.2f}, "
                f"vmax_frac={cfg.vmax_frac:.2f}, "
                f"gens={cfg.max_generations:4d} | "
                f"mean_best={cfg.mean_best:.3e}, "
                f"median_best={cfg.median_best:.3e}, "
                f"time={cfg.mean_time_sec:.3f} s\n"
            )
            f.write(line)

    print(f"\nЛучшие конфигурации сохранены в: {best_path}")


if __name__ == "__main__":
    main()
