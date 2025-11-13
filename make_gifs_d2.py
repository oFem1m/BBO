from __future__ import annotations

import io
import os
from dataclasses import dataclass
from typing import Callable, Tuple, Dict, Any, List

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v2 as imageio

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
class Problem2D:
    name: str
    func: Callable[[np.ndarray], np.ndarray]
    bounds: Any


def get_problems_2d() -> List[Problem2D]:
    probs: List[Problem2D] = []

    probs.append(Problem2D("Sphere", sphere, (-5.12, 5.12)))
    probs.append(Problem2D("Rastrigin", rastrigin, (-5.12, 5.12)))
    probs.append(Problem2D("Ackley", ackley, (-32.768, 32.768)))
    probs.append(Problem2D("Bukin6", bukin6, [(-15.0, -5.0), (-3.0, 3.0)]))
    return probs


def make_bounds_list(bounds, dims: int = 2):
    if isinstance(bounds, (list, tuple)) and bounds and isinstance(bounds[0], (list, tuple)):
        return list(bounds)
    low, high = bounds
    return [(low, high)] * dims


def extract_positions(result: Dict[str, Any]) -> np.ndarray | None:
    if "final_positions" in result:
        arr = np.asarray(result["final_positions"], dtype=float)
        if arr.ndim == 2 and arr.shape[1] == 2:
            return arr

    candidate_keys = ["final_population", "population", "habitats", "X"]
    for key in candidate_keys:
        if key in result:
            arr = np.asarray(result[key], dtype=float)
            if arr.ndim == 2 and arr.shape[1] == 2:
                return arr

    if "best_x" in result:
        bx = np.asarray(result["best_x"], dtype=float).reshape(1, -1)
        if bx.shape[1] == 2:
            return bx

    return None


def make_background_contour(prob: Problem2D, grid_n: int = 200):
    if isinstance(prob.bounds, list):
        (lx, hx), (ly, hy) = prob.bounds
    else:
        low, high = prob.bounds
        lx = ly = low
        hx = hy = high

    xs = np.linspace(lx, hx, grid_n)
    ys = np.linspace(ly, hy, grid_n)
    Xg, Yg = np.meshgrid(xs, ys)
    pts = np.stack([Xg.ravel(), Yg.ravel()], axis=1)
    Z = prob.func(pts)
    Z = np.asarray(Z, dtype=float).reshape(Xg.shape)
    return xs, ys, Xg, Yg, Z


def plot_frame(prob: Problem2D,
               method_name: str,
               gen: int,
               xs, ys, Xg, Yg, Z,
               positions: np.ndarray) -> np.ndarray:
    fig, ax = plt.subplots(figsize=(5, 4))

    cs = ax.contourf(Xg, Yg, Z, levels=30, cmap="viridis")
    ax.contour(Xg, Yg, Z, levels=15, colors="k", alpha=0.2, linewidths=0.3)

    if positions is not None and len(positions) > 0:
        vals = prob.func(positions)
        vals = np.asarray(vals, dtype=float)
        best_idx = int(np.argmin(vals))

        ax.scatter(positions[:, 0], positions[:, 1],
                   s=20, c="white", edgecolors="black", alpha=0.7, label="population")
        ax.scatter(positions[best_idx, 0], positions[best_idx, 1],
                   s=60, c="red", marker="*", edgecolors="black", label="best")

    ax.set_title(f"{method_name} on {prob.name} (d=2), gen={gen}")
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
                                    prob: Problem2D,
                                    out_path: str,
                                    max_gens: int = 50,
                                    base_seed: int = 1234):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    xs, ys, Xg, Yg, Z = make_background_contour(prob, grid_n=200)

    key_pd = (prob.name, 2)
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

    bounds_list = make_bounds_list(prob.bounds, dims=2)

    for g in range(1, max_gens + 1):
        if method_key == "classic":
            cfg = BBOConfigClassic(
                pop_size=pop_size,
                dims=2,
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
                dims=2,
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
                dims=2,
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
                dims=2,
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

        pos = extract_positions(res)
        if pos is None:

            if "best_x" in res:
                bx = np.asarray(res["best_x"], dtype=float).reshape(1, -1)
                if bx.shape[1] == 2:
                    pos = bx

        frame = plot_frame(prob, method_key, g, xs, ys, Xg, Yg, Z, pos)
        frames.append(frame)

    imageio.mimsave(out_path, frames, duration=0.15)
    print(f"Saved GIF: {out_path}")


def main():
    problems = get_problems_2d()
    methods = ["classic", "sinusoidal", "mixed", "pso"]
    outdir = "gifs"

    for prob in problems:
        for method in methods:
            fname = f"{prob.name}_d2_{method}.gif"
            out_path = os.path.join(outdir, fname)
            make_gif_for_method_and_problem(method, prob, out_path,
                                            max_gens=50,
                                            base_seed=42)


if __name__ == "__main__":
    main()
