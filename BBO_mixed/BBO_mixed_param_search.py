"""
Поиск (грубых) оптимальных параметров для BBO со смешанной миграцией (BBO_Mixed)
на наборе тестовых функций.

- перебираем сетку параметров (pop_size, mutation_rate, elite_count, mix_alpha)
- для каждого набора параметров и каждой тестовой задачи запускаем алгоритм несколько раз с разными seed
- считаем среднее лучшее значение целевой функции и время
- сохраняем результаты в CSV и печатаем лучшую конфигурацию для каждой задачи

Примеры запуска:

    python BBO_mixed_param_search.py --runs 10 --gens 200 --workers 4

Быстрый тест:

    FAST_TEST=1 python BBO_mixed_param_search.py --runs 3 --gens 50 --workers 4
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
    from BBO_mixed import BBOConfig, BBO_Mixed
except ImportError:
    from BBO_mixed.BBO_mixed import BBOConfig, BBO_Mixed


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

    При fast=True сетка урезана для отладки:
      - только один pop_size
      - 2 значения mutation_rate
      - 2 значения elite_count
      - 3 значения mix_alpha

    В обычном режиме:
      - 3 размера популяции (30, 50, 80)
      - 4 скорости мутации
      - 3 значения числа элит
      - 5 значений mix_alpha от чисто синусоидальной (0.0) до чисто линейной (1.0)
    """
    if fast:
        pop_sizes = [30]
        mutation_rates = [0.005, 0.01]
        elite_counts = [1, 2]
        mix_alphas = [0.25, 0.5, 0.75]
    else:
        pop_sizes = [30, 50, 80]
        mutation_rates = [0.001, 0.005, 0.01, 0.02]
        elite_counts = [1, 2, 3]
        mix_alphas = [0.0, 0.25, 0.5, 0.75, 1.0]

    return pop_sizes, mutation_rates, elite_counts, mix_alphas


@dataclass
class ConfigResult:
    problem_id: str
    pop_size: int
    mutation_rate: float
    elite_count: int
    mix_alpha: float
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
    Запуск BBO_Mixed для одной задачи и одного набора параметров.

    Отдельная функция нужна, чтобы её можно было передавать в ProcessPoolExecutor.
    """
    (
        prob,
        max_generations,
        runs,
        base_seed,
        pop_size,
        mutation_rate,
        elite_count,
        mix_alpha,
    ) = args

    best_values: List[float] = []
    times: List[float] = []

    for run_idx in range(runs):
        seed = base_seed + run_idx
        cfg = BBOConfig(
            pop_size=pop_size,
            dims=prob.dims,
            bounds=prob.bounds,
            max_generations=max_generations,
            mutation_rate=mutation_rate,
            elite_count=elite_count,
            random_seed=seed,
            forbid_self_donation=True,
            mix_alpha=mix_alpha,
        )

        algo = BBO_Mixed(cfg, objective=prob.func)

        t0 = time.perf_counter()
        res: Dict[str, Any] = algo.optimize()
        t1 = time.perf_counter()

        best_f = float(res.get("best_f", np.min(res.get("final_fitness"))))
        best_values.append(best_f)
        times.append(t1 - t0)

    best_values_arr = np.array(best_values, dtype=float)
    times_arr = np.array(times, dtype=float)

    return ConfigResult(
        problem_id=prob.id,
        pop_size=pop_size,
        mutation_rate=mutation_rate,
        elite_count=elite_count,
        mix_alpha=mix_alpha,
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
    pop_sizes, mutation_rates, elite_counts, mix_alphas = get_param_grid(fast)
    results: List[ConfigResult] = []

    print(f"\n--- Problem {prob.id} ---")

    param_combos: List[Tuple[int, float, int, float]] = []
    for pop_size in pop_sizes:
        for mutation_rate in mutation_rates:
            for elite_count in elite_counts:
                if elite_count >= pop_size:
                    continue
                for mix_alpha in mix_alphas:
                    param_combos.append((pop_size, mutation_rate, elite_count, mix_alpha))

    total_combos = len(param_combos)
    print(f"  Всего комбинаций параметров: {total_combos}")

    if workers <= 1:
        combo_index = 0
        for pop_size, mutation_rate, elite_count, mix_alpha in param_combos:
            combo_index += 1
            print(
                f"  [{combo_index:3d}/{total_combos:3d}] "
                f"pop={pop_size:3d}, mut={mutation_rate:.4f}, "
                f"elites={elite_count}, alpha={mix_alpha:.2f}",
                flush=True,
            )
            cfg_args = (
                prob,
                max_generations,
                runs,
                base_seed,
                pop_size,
                mutation_rate,
                elite_count,
                mix_alpha,
            )
            result = _evaluate_config_for_problem(cfg_args)
            results.append(result)

        return results

    print(f"  Используем параллелизм: workers={workers}")

    tasks = []
    for pop_size, mutation_rate, elite_count, mix_alpha in param_combos:
        args_tuple = (
            prob,
            max_generations,
            runs,
            base_seed,
            pop_size,
            mutation_rate,
            elite_count,
            mix_alpha,
        )
        tasks.append((args_tuple, (pop_size, mutation_rate, elite_count, mix_alpha)))

    with ProcessPoolExecutor(max_workers=workers) as executor:
        future_to_params: Dict = {}
        for i, (cfg_args, (pop_size, mutation_rate, elite_count, mix_alpha)) in enumerate(tasks, start=1):
            future = executor.submit(_evaluate_config_for_problem, cfg_args)
            future_to_params[future] = (i, pop_size, mutation_rate, elite_count, mix_alpha)

        for future in as_completed(future_to_params):
            idx, pop_size, mutation_rate, elite_count, mix_alpha = future_to_params[future]
            try:
                result = future.result()
                results.append(result)
                print(
                    f"  [{idx:3d}/{total_combos:3d}] "
                    f"pop={pop_size:3d}, mut={mutation_rate:.4f}, "
                    f"elites={elite_count}, alpha={mix_alpha:.2f}",
                    flush=True,
                )
            except Exception as e:
                print(
                    f"  [ERROR] combo {idx}/{total_combos} "
                    f"pop={pop_size}, mut={mutation_rate}, "
                    f"elites={elite_count}, alpha={mix_alpha:.2f}: {e}",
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
        "pop_size",
        "mutation_rate",
        "elite_count",
        "mix_alpha",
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
                "mutation_rate": r.mutation_rate,
                "elite_count": r.elite_count,
                "mix_alpha": r.mix_alpha,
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
        description="Поиск хороших параметров для BBO_Mixed на тестовых функциях."
    )
    parser.add_argument("--runs", type=int, default=10, help="Количество запусков для каждой конфигурации")
    parser.add_argument("--gens", type=int, default=200, help="Число поколений (max_generations)")
    parser.add_argument("--outdir", type=str, default="results_bbo_mixed", help="Папка для сохранения CSV")
    parser.add_argument(
        "--bestfile",
        type=str,
        default="bbo_mixed_best_params.txt",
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

    csv_path = os.path.join(args.outdir, "bbo_mixed_param_search.csv")
    save_results_csv(all_results, csv_path)

    print(f"\nВсе результаты сохранены в: {csv_path}")

    print("\n=== Лучшие конфигурации по задачам (по mean_best) ===")
    best_configs = choose_best_configs(all_results)
    for cfg in sorted(best_configs, key=lambda c: c.problem_id):
        print(
            f"{cfg.problem_id:15s} | "
            f"pop={cfg.pop_size:3d}, "
            f"mut={cfg.mutation_rate:.4f}, "
            f"elites={cfg.elite_count:2d}, "
            f"alpha={cfg.mix_alpha:.2f}, "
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
                f"pop={cfg.pop_size:3d}, "
                f"mut={cfg.mutation_rate:.4f}, "
                f"elites={cfg.elite_count:2d}, "
                f"alpha={cfg.mix_alpha:.2f}, "
                f"gens={cfg.max_generations:4d} | "
                f"mean_best={cfg.mean_best:.3e}, "
                f"median_best={cfg.median_best:.3e}, "
                f"time={cfg.mean_time_sec:.3f} s\n"
            )
            f.write(line)

    print(f"\nЛучшие конфигурации сохранены в: {best_path}")


if __name__ == "__main__":
    main()
