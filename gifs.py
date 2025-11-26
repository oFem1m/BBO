"""
Визуализация сходимости методов BBO/PSO на тестовых функциях в виде GIF.

Для выбранной размерности d (2, 10, 30, 50) строятся GIF-анимации
для методов:
  - classic       (ClassicBBO)
  - sinusoidal    (BBO_Sinusoidal)
  - mixed         (BBO_Mixed)
  - pso           (PSO)

и функций:
  - Sphere
  - Rastrigin
  - Ackley
  - Bukin6 (только для d = 2)

Всего:
  - d = 2  ->  4 функции × 4 метода = 16 GIF
  - d = 10/30/50 -> 3 функции × 4 метода = 12 GIF

Каждый GIF показывает:
  - фон: контурный график функции по первым двум координатам
         (для d > 2 остальные координаты считаются равными 0)
  - точки популяции/роя, выделена лучшая точка

Используются оптимальные параметры, полученные ранее и сохранённые
в benchmark_tests.py (BEST_BBO_*_PARAMS, BEST_PSO_PARAMS).

Примеры запуска:
  python gifs.py --dims 2

  для d=10 (12 GIF), 80 поколений, результаты в папке gifs
  python gifs.py --dims 10 --gens 80 --outdir gifs
"""

from __future__ import annotations

import argparse
import io
import os
from dataclasses import dataclass
from typing import Callable, Tuple, Dict, Any, List

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v2 as imageio
from concurrent.futures import ProcessPoolExecutor

from test_functions import sphere, rastrigin, ackley, bukin6
from BBO_classic.BBO_classic import BBOConfig as BBOConfigClassic, ClassicBBO
from BBO_sinusoidal.BBO_sinusoidal import BBOConfig as BBOConfigSin, BBO_Sinusoidal
from BBO_mixed.BBO_mixed import BBOConfig as BBOConfigMixed, BBO_Mixed
from PSO.PSO import PSOConfig, PSO

from benchmark_tests import (
    BEST_BBO_CLASSIC_PARAMS,
    BEST_BBO_SINUS_PARAMS,
    BEST_BBO_MIXED_PARAMS,
    BEST_PSO_PARAMS,
)


@dataclass
class ProblemND:
    name: str
    func: Callable[[np.ndarray], np.ndarray]
    dims: int
    bounds: Any


def get_problems_for_dims(d: int) -> List[ProblemND]:
    probs: List[ProblemND] = []

    if d in (2, 10, 30, 50):
        probs.append(ProblemND("Sphere", sphere, d, (-5.12, 5.12)))
        probs.append(ProblemND("Rastrigin", rastrigin, d, (-5.12, 5.12)))
        probs.append(ProblemND("Ackley", ackley, d, (-32.768, 32.768)))
        if d == 2:
            probs.append(ProblemND("Bukin6", bukin6, 2, [(-15.0, -5.0), (-3.0, 3.0)]))
    else:
        raise ValueError(f"Неподдерживаемая размерность d={d}. Ожидается одна из {{2,10,30,50}}.")

    return probs


def make_bounds_list(bounds: Any, dims: int) -> List[Tuple[float, float]]:
    if isinstance(bounds, (list, tuple)) and bounds and isinstance(bounds[0], (list, tuple)):
        return list(bounds)
    low, high = bounds
    return [(low, high)] * dims


def extract_positions(result: Dict[str, Any], dims: int) -> np.ndarray | None:
    if "final_positions" in result:
        arr = np.asarray(result["final_positions"], dtype=float)
        if arr.ndim == 2 and arr.shape[1] == dims:
            return arr[:, :2]

    candidate_keys = ["final_population", "population", "habitats", "X"]
    for key in candidate_keys:
        if key in result:
            arr = np.asarray(result[key], dtype=float)
            if arr.ndim == 2 and arr.shape[1] == dims:
                return arr[:, :2]

    if "best_x" in result:
        bx = np.asarray(result["best_x"], dtype=float).reshape(1, -1)
        if bx.shape[1] == dims:
            return bx[:, :2]

    return None


def make_background_contour(prob: ProblemND, grid_n: int = 200):
    dims = prob.dims

    if isinstance(prob.bounds, list):
        (lx, hx), (ly, hy) = prob.bounds
    else:
        low, high = prob.bounds
        lx = ly = low
        hx = hy = high

    xs = np.linspace(lx, hx, grid_n)
    ys = np.linspace(ly, hy, grid_n)
    Xg, Yg = np.meshgrid(xs, ys)

    pts = np.zeros((Xg.size, dims), dtype=float)
    pts[:, 0] = Xg.ravel()
    pts[:, 1] = Yg.ravel()
    Z = prob.func(pts)
    Z = np.asarray(Z, dtype=float).reshape(Xg.shape)
    return xs, ys, Xg, Yg, Z


def plot_frame(prob: ProblemND,
               method_title: str,
               gen: int,
               xs, ys, Xg, Yg, Z,
               positions: np.ndarray | None) -> np.ndarray:
    fig, ax = plt.subplots(figsize=(5, 4))

    cs = ax.contourf(Xg, Yg, Z, levels=30, cmap="viridis")
    ax.contour(Xg, Yg, Z, levels=15, colors="k", alpha=0.2, linewidths=0.3)

    if positions is not None and len(positions) > 0:
        dims = prob.dims
        pts_full = np.zeros((positions.shape[0], dims), dtype=float)
        pts_full[:, 0:2] = positions[:, 0:2]
        vals = prob.func(pts_full)
        vals = np.asarray(vals, dtype=float)
        best_idx = int(np.argmin(vals))

        ax.scatter(positions[:, 0], positions[:, 1],
                   s=20, c="white", edgecolors="black", alpha=0.7, label="population")
        ax.scatter(positions[best_idx, 0], positions[best_idx, 1],
                   s=60, c="red", marker="*", edgecolors="black", label="best")

    ax.set_title(f"{method_title} on {prob.name} (d={prob.dims}), gen={gen}")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlim(xs[0], xs[-1])
    ax.set_ylim(ys[0], ys[-1])
    ax.grid(alpha=0.2)

    fig.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    buf.seek(0)
    img = imageio.imread(buf)
    buf.close()
    return img


def make_gif_for_method_and_problem(method_key: str,
                                    prob: ProblemND,
                                    out_path: str,
                                    max_gens: int = 50,
                                    base_seed: int = 42):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    xs, ys, Xg, Yg, Z = make_background_contour(prob, grid_n=200)
    dims = prob.dims

    key_pd = (prob.name, dims)
    frames: List[np.ndarray] = []

    if method_key == "classic":
        pop_size, mutation, elites = BEST_BBO_CLASSIC_PARAMS.get(key_pd, (50, 0.01, 2))
    elif method_key == "sinusoidal":
        pop_size, mutation, elites = BEST_BBO_SINUS_PARAMS.get(key_pd, (50, 0.01, 2))
    elif method_key == "mixed":
        pop_size, mutation, elites, mix_alpha = BEST_BBO_MIXED_PARAMS.get(
            key_pd, (50, 0.01, 2, 0.5)
        )
    elif method_key == "pso":
        swarm_size, c1, c2, vmax_frac = BEST_PSO_PARAMS.get(
            key_pd, (50, 2.0, 2.0, 0.2)
        )
    else:
        raise ValueError(f"Unknown method_key: {method_key}")

    bounds_list = make_bounds_list(prob.bounds, dims=dims)

    method_title_map = {
        "classic": "Classic BBO",
        "sinusoidal": "Sinusoidal BBO",
        "mixed": "Mixed BBO",
        "pso": "PSO",
    }
    method_title = method_title_map.get(method_key, method_key)

    for g in range(1, max_gens + 1):
        if method_key == "classic":
            cfg = BBOConfigClassic(
                pop_size=pop_size,
                dims=dims,
                bounds=bounds_list,
                max_generations=g,
                mutation_rate=mutation,
                elite_count=elites,
                random_seed=base_seed,
            )
            algo = ClassicBBO(cfg, objective=prob.func)
        elif method_key == "sinusoidal":
            cfg = BBOConfigSin(
                pop_size=pop_size,
                dims=dims,
                bounds=bounds_list,
                max_generations=g,
                mutation_rate=mutation,
                elite_count=elites,
                random_seed=base_seed,
            )
            algo = BBO_Sinusoidal(cfg, objective=prob.func)
        elif method_key == "mixed":
            cfg = BBOConfigMixed(
                pop_size=pop_size,
                dims=dims,
                bounds=bounds_list,
                max_generations=g,
                mutation_rate=mutation,
                elite_count=elites,
                mix_alpha=mix_alpha,
                random_seed=base_seed,
            )
            algo = BBO_Mixed(cfg, objective=prob.func)
        elif method_key == "pso":
            cfg = PSOConfig(
                swarm_size=swarm_size,
                dims=dims,
                bounds=bounds_list,
                max_generations=g,
                c1=c1,
                c2=c2,
                vmax_frac=vmax_frac,
                random_seed=base_seed,
            )
            algo = PSO(cfg, objective=prob.func)
        else:
            raise ValueError(f"Unknown method_key: {method_key}")

        res = algo.optimize()
        pos2 = extract_positions(res, dims=dims)

        frame = plot_frame(prob, method_title, g, xs, ys, Xg, Yg, Z, pos2)
        frames.append(frame)

    imageio.mimsave(out_path, frames, duration=0.15)
    print(f"Saved GIF: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Генерация GIF-анимаций для BBO/PSO на тестовых функциях.")
    parser.add_argument(
        "--dims",
        type=int,
        default=2,
        choices=[2, 10, 30, 50],
        help="Размерность задачи (2, 10, 30, 50). Для d>2 визуализируются первые две координаты.",
    )
    parser.add_argument(
        "--gens",
        type=int,
        default=50,
        help="Число поколений/итераций для визуализации (число кадров GIF).",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="gifs",
        help="Папка для сохранения GIF.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Базовый seed для генератора случайных чисел алгоритма.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Число процессов для параллельной генерации GIF (1 = без параллелизма).",
    )
    args = parser.parse_args()

    problems = get_problems_for_dims(args.dims)
    methods = ["classic", "sinusoidal", "mixed", "pso"]

    os.makedirs(args.outdir, exist_ok=True)

    tasks = []
    for prob in problems:
        for method in methods:
            fname = f"{prob.name}_d{prob.dims}_{method}.gif"
            out_path = os.path.join(args.outdir, fname)
            tasks.append((method, prob, out_path, args.gens, args.seed))

    if args.workers <= 1:
        for method, prob, out_path, gens, seed in tasks:
            make_gif_for_method_and_problem(
                method_key=method,
                prob=prob,
                out_path=out_path,
                max_gens=gens,
                base_seed=seed,
            )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = []
            for method, prob, out_path, gens, seed in tasks:
                futures.append(
                    ex.submit(
                        make_gif_for_method_and_problem,
                        method,
                        prob,
                        out_path,
                        gens,
                        seed,
                    )
                )
            for f in futures:
                f.result()


if __name__ == "__main__":
    main()