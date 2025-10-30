"""
Набор тестов и бенчмарков для сравнения 4 методов оптимизации:
- Классический BBO на основе частичной иммиграции
- BBO с синусоидальной миграцией
- BBO со смешанной миграцией
- Метод роя частиц PSO (gbest)

Цели тестов:
- Сравнить точность (лучшее найденное значение)
- Оценить скорость сходимости (поколение достижения целевой точности)
- Стабильность (распределение по запускам, доля успешных запусков)
- Время работы

Файл сохраняет результаты в CSV и рисует графики сходимости.
Комментарии только в ASCII.
"""
from __future__ import annotations
import argparse
import importlib
import json
import math
import os
import statistics as stats
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple, Any

import numpy as np
import matplotlib.pyplot as plt

# тестовые функции вынесены в отдельный файл
from test_functions import sphere, rastrigin, ackley


# -------------------------------
# Утилиты динамического импорта
# -------------------------------

def _try_import(module_names: List[str]):
    err = None
    for name in module_names:
        try:
            return importlib.import_module(name)
        except Exception as e:
            err = e
    raise ImportError(f"Не удалось импортировать из вариантов {module_names}: {err}")


def resolve_algorithms():
    """Пытаемся гибко импортировать классы и конфиги из возможных модулей.
    Это позволяет использовать разные имена файлов в проекте.
    """
    mods: Dict[str, Any] = {}

    classic_mod = _try_import([
        "classic_bbo_partial_immigration",  # имя, созданное в этом проекте
        "BBO_classic", "bbo_classic", "classic_bbo"
    ])
    sinus_mod = _try_import(["bbo_sinusoidal_migration", "BBO_sinusoidal"])
    mixed_mod = _try_import(["BBO_mixed", "bbo_mixed_migration"])
    pso_mod = _try_import(["PSO", "pso"])

    mods["classic"] = {
        "Config": getattr(classic_mod, "BBOConfig"),
        "Algo": getattr(classic_mod, "ClassicBBO"),
    }
    mods["sinusoidal"] = {
        "Config": getattr(sinus_mod, "BBOConfig"),
        "Algo": getattr(sinus_mod, "BBO_Sinusoidal"),
    }
    mods["mixed"] = {
        "Config": getattr(mixed_mod, "BBOConfig"),
        "Algo": getattr(mixed_mod, "BBO_Mixed"),
    }
    mods["pso"] = {
        "Config": getattr(pso_mod, "PSOConfig"),
        "Algo": getattr(pso_mod, "PSO"),
    }
    return mods


# -------------------------------
# Бенчмарк логика
# -------------------------------

@dataclass
class Problem:
    name: str
    func: Callable[[np.ndarray], np.ndarray]
    dims: int
    bounds: Tuple[float, float]
    f_star: float
    tol: float  # цель по точности для успеха


def default_problems() -> List[Problem]:
    # типичные границы
    return [
        Problem("Sphere", sphere, 10, (-5.12, 5.12), 0.0, 1e-8),
        Problem("Sphere", sphere, 30, (-5.12, 5.12), 0.0, 1e-6),
        Problem("Rastrigin", rastrigin, 10, (-5.12, 5.12), 0.0, 1e-2),
        Problem("Rastrigin", rastrigin, 30, (-5.12, 5.12), 0.0, 5e-2),
        Problem("Ackley", ackley, 10, (-32.768, 32.768), 0.0, 1e-3),
        Problem("Ackley", ackley, 30, (-32.768, 32.768), 0.0, 5e-3),
    ]


@dataclass
class RunResult:
    best_f: float
    best_history: List[float]
    time_sec: float
    reached_tol_gen: int  # -1 если не достигнута цель


def run_single(method_key: str, mods: Dict[str, Any], prob: Problem, seed: int,
               gens: int, size: int, mutation: float, elites: int, mix_alpha: float) -> RunResult:
    low, high = prob.bounds
    bounds = [(low, high)] * prob.dims

    t0 = time.perf_counter()

    if method_key == "classic":
        Config, Algo = mods["classic"]["Config"], mods["classic"]["Algo"]
        cfg = Config(pop_size=size, dims=prob.dims, bounds=bounds,
                     max_generations=gens, mutation_rate=mutation, elite_count=elites,
                     random_seed=seed)
        algo = Algo(cfg, objective=prob.func)
    elif method_key == "sinusoidal":
        Config, Algo = mods["sinusoidal"]["Config"], mods["sinusoidal"]["Algo"]
        cfg = Config(pop_size=size, dims=prob.dims, bounds=bounds,
                     max_generations=gens, mutation_rate=mutation, elite_count=elites,
                     random_seed=seed)
        algo = Algo(cfg, objective=prob.func)
    elif method_key == "mixed":
        Config, Algo = mods["mixed"]["Config"], mods["mixed"]["Algo"]
        cfg = Config(pop_size=size, dims=prob.dims, bounds=bounds,
                     max_generations=gens, mutation_rate=mutation, elite_count=elites,
                     random_seed=seed, mix_alpha=mix_alpha)
        algo = Algo(cfg, objective=prob.func)
    elif method_key == "pso":
        Config, Algo = mods["pso"]["Config"], mods["pso"]["Algo"]
        cfg = Config(swarm_size=size, dims=prob.dims, bounds=bounds,
                     max_generations=gens, random_seed=seed)
        algo = Algo(cfg, objective=prob.func)
    else:
        raise ValueError(f"Неизвестный метод {method_key}")

    res = algo.optimize()
    t1 = time.perf_counter()

    best_f = float(res["best_f"]) if "best_f" in res else float(np.min(res.get("final_fitness", [math.inf])))
    hist = [float(x) for x in res.get("history_best_f", [])]

    # поколение достижения цели
    goal = prob.f_star + prob.tol
    reached_gen = -1
    for i, v in enumerate(hist):
        if v <= goal:
            reached_gen = i  # i соответствует поколению
            break

    return RunResult(best_f=best_f, best_history=hist, time_sec=(t1 - t0), reached_tol_gen=reached_gen)


# -------------------------------
# Аналитика и визуализация
# -------------------------------

def summarize_runs(runs: List[RunResult], f_star: float, tol: float) -> Dict[str, Any]:
    bests = [r.best_f for r in runs]
    times = [r.time_sec for r in runs]
    reaches = [r.reached_tol_gen for r in runs if r.reached_tol_gen >= 0]

    success = sum(1 for r in runs if r.best_f <= f_star + tol)
    success_rate = success / len(runs)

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


def aggregate_history(runs: List[RunResult], max_len: int) -> Dict[str, np.ndarray]:
    # выравниваем истории по длине, дополняем последним значением
    arr = np.zeros((len(runs), max_len), dtype=float)
    for i, r in enumerate(runs):
        h = r.best_history
        if not h:
            arr[i, :] = np.nan
            continue
        L = min(len(h), max_len)
        arr[i, :L] = h[:L]
        if L < max_len:
            arr[i, L:] = h[L-1]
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
        # для наглядности рисуем лог10(f - f*) где возможно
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


# -------------------------------
# Главная функция
# -------------------------------

def main():
    parser = argparse.ArgumentParser(description="Бенчмарк BBO и PSO")
    parser.add_argument("--runs", type=int, default=10, help="число повторов")
    parser.add_argument("--gens", type=int, default=200, help="число поколений/итераций")
    parser.add_argument("--size", type=int, default=50, help="размер популяции/роя")
    parser.add_argument("--mutation", type=float, default=0.01, help="вероятность мутации для BBO")
    parser.add_argument("--elites", type=int, default=2, help="число элитных особей для BBO")
    parser.add_argument("--mix_alpha", type=float, default=0.5, help="доля линейной миграции в смешанной BBO")
    parser.add_argument("--outdir", type=str, default="results", help="папка для сохранения результатов")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    mods = resolve_algorithms()

    problems = default_problems()
    methods = ["classic", "sinusoidal", "mixed", "pso"]

    all_summary: Dict[str, Any] = {}

    for prob in problems:
        print(f"=== Problem {prob.name} d={prob.dims} ===")
        # собираем результаты по методам
        per_method_runs: Dict[str, List[RunResult]] = {m: [] for m in methods}

        for method in methods:
            for r in range(args.runs):
                seed = 1000 * r + hash((prob.name, prob.dims, method)) % 1000
                res = run_single(method, mods, prob, seed, args.gens, args.size,
                                 args.mutation, args.elites, args.mix_alpha)
                per_method_runs[method].append(res)

        # сводка и сохранение
        key = f"{prob.name}_d{prob.dims}"
        all_summary[key] = {}
        for method in methods:
            summ = summarize_runs(per_method_runs[method], prob.f_star, prob.tol)
            all_summary[key][method] = summ

        # сохраняем CSV по лучшим значениям
        csv_path = os.path.join(args.outdir, f"{key}_bests.csv")
        with open(csv_path, "w", encoding="utf-8") as f:
            header = ["method"] + [f"run{i}" for i in range(args.runs)]
            f.write(",".join(header) + "\n")
            for m in methods:
                row = [m] + [f"{x.best_f:.6e}" for x in per_method_runs[m]]
                f.write(",".join(row) + "\n")

        # график сходимости по медиане с IQR
        plot_path = os.path.join(args.outdir, f"{key}_convergence.png")
        plot_convergence(plot_path, f"{prob.name} d={prob.dims}", per_method_runs, args.gens, prob.f_star)

    # сохраняем JSON со сводной статистикой
    json_path = os.path.join(args.outdir, "summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_summary, f, ensure_ascii=False, indent=2)

    # выводим краткую сводку в консоль
    print("\n=== SUMMARY ===")
    for key, methods_dict in all_summary.items():
        print(key)
        for m, summ in methods_dict.items():
            print(f"  {m}: mean_best={summ['mean_best']:.3e}, time_med={summ['time_median']:.3f}s, success={summ['success_rate']:.2f}")


if __name__ == "__main__":
    main()
