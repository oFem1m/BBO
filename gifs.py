"""
Визуализация сходимости методов BBO/PSO на тестовых функциях в виде GIF.

Для выбранной размерности d (2, 10, 30, 50) строятся GIF-анимации
для методов:
  - classic        (ClassicBBO)
  - classic_mod    (ClassicBBO_Modified)
  - sinusoidal     (BBO_Sinusoidal)
  - sinusoidal_mod (BBO_Sinusoidal_Modified)
  - mixed          (BBO_Mixed)
  - mixed_mod      (BBO_Mixed_Modified)
  - pso            (PSO)

и функций:
  - Sphere
  - Rastrigin
  - Ackley
  - Bukin6 (только для d = 2)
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
from BBO_classic.BBO_classic_modified import BBOConfigModified as BBOConfigClassicMod, ClassicBBO_Modified
from BBO_sinusoidal.BBO_sinusoidal import BBOConfig as BBOConfigSin, BBO_Sinusoidal
from BBO_sinusoidal.BBO_sinusoidal_modified import BBOConfigSinModified, BBO_Sinusoidal_Modified
from BBO_mixed.BBO_mixed import BBOConfig as BBOConfigMixed, BBO_Mixed
from BBO_mixed.BBO_mixed_modified import BBOConfigMixedModified, BBO_Mixed_Modified
from PSO.PSO import PSOConfig, PSO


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

    ax.contourf(Xg, Yg, Z, levels=30, cmap="viridis")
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


def _parse_problem_id(problem_id: str) -> Tuple[str, int]:
    name, d = problem_id.split("_d")
    return name, int(d)


def _parse_kv_block(block: str) -> Dict[str, str]:
    parts = [p.strip() for p in block.split(",")]
    vals: Dict[str, str] = {}
    for p in parts:
        if "=" not in p:
            continue
        k, v = [x.strip() for x in p.split("=", 1)]
        vals[k] = v
    return vals


def load_best_params_bbo_classic(path: str) -> Dict[Tuple[str, int], Tuple[int, float, int]]:
    res: Dict[Tuple[str, int], Tuple[int, float, int]] = {}
    if not os.path.isfile(path):
        return res
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("===") or "|" not in line:
                continue
            left, rest = line.split("|", 1)
            pid = left.strip()
            name, dims = _parse_problem_id(pid)
            vals = _parse_kv_block(rest.split("|")[0])
            try:
                pop = int(vals.get("pop"))
                mut = float(vals.get("mut"))
                elites = int(vals.get("elites"))
            except Exception:
                continue
            res[(name, dims)] = (pop, mut, elites)
    return res


def load_best_params_bbo_classic_mod(path: str) -> Dict[Tuple[str, int], Dict[str, Any]]:
    res: Dict[Tuple[str, int], Dict[str, Any]] = {}
    if not os.path.isfile(path):
        return res
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("===") or "|" not in line:
                continue
            left, rest = line.split("|", 1)
            pid = left.strip()
            name, dims = _parse_problem_id(pid)
            vals = _parse_kv_block(rest.split("|")[0])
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


def load_best_params_bbo_sin(path: str) -> Dict[Tuple[str, int], Tuple[int, float, int]]:
    res: Dict[Tuple[str, int], Tuple[int, float, int]] = {}
    if not os.path.isfile(path):
        return res
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("===") or "|" not in line:
                continue
            left, rest = line.split("|", 1)
            pid = left.strip()
            name, dims = _parse_problem_id(pid)
            vals = _parse_kv_block(rest.split("|")[0])
            try:
                pop = int(vals.get("pop"))
                mut = float(vals.get("mut"))
                elites = int(vals.get("elites"))
            except Exception:
                continue
            res[(name, dims)] = (pop, mut, elites)
    return res


def load_best_params_bbo_sin_mod(path: str) -> Dict[Tuple[str, int], Dict[str, Any]]:
    res: Dict[Tuple[str, int], Dict[str, Any]] = {}
    if not os.path.isfile(path):
        return res
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("===") or "|" not in line:
                continue
            left, rest = line.split("|", 1)
            pid = left.strip()
            name, dims = _parse_problem_id(pid)
            vals = _parse_kv_block(rest.split("|")[0])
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


def load_best_params_bbo_mixed(path: str) -> Dict[Tuple[str, int], Tuple[int, float, int, float]]:
    res: Dict[Tuple[str, int], Tuple[int, float, int, float]] = {}
    if not os.path.isfile(path):
        return res
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("===") or "|" not in line:
                continue
            left, rest = line.split("|", 1)
            pid = left.strip()
            name, dims = _parse_problem_id(pid)
            vals = _parse_kv_block(rest.split("|")[0])
            try:
                pop = int(vals.get("pop"))
                mut = float(vals.get("mut"))
                elites = int(vals.get("elites"))
                alpha = float(vals.get("alpha"))
            except Exception:
                continue
            res[(name, dims)] = (pop, mut, elites, alpha)
    return res


def load_best_params_bbo_mixed_mod(path: str) -> Dict[Tuple[str, int], Dict[str, Any]]:
    res: Dict[Tuple[str, int], Dict[str, Any]] = {}
    if not os.path.isfile(path):
        return res
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("===") or "|" not in line:
                continue
            left, rest = line.split("|", 1)
            pid = left.strip()
            name, dims = _parse_problem_id(pid)
            vals = _parse_kv_block(rest.split("|")[0])
            try:
                pop = int(vals.get("pop"))
                mut_start = float(vals.get("mut_start"))
                mut_end = float(vals.get("mut_end"))
                elites = int(vals.get("elites"))
                stag = int(vals.get("stag"))
                restart_frac = float(vals.get("restart_frac"))
                boost = float(vals.get("boost"))
                mix_alpha = float(vals.get("mix_alpha"))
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
                "mix_alpha": mix_alpha,
                "enable_local_search": enable_local_search,
                "local_search_interval": ls_interval,
                "local_search_count": ls_count,
                "local_search_steps": ls_steps,
                "local_search_step_start": ls_step_start,
                "local_search_step_end": ls_step_end,
            }
    return res


def load_best_params_pso(path: str) -> Dict[Tuple[str, int], Tuple[int, float, float, float]]:
    res: Dict[Tuple[str, int], Tuple[int, float, float, float]] = {}
    if not os.path.isfile(path):
        return res
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("===") or "|" not in line:
                continue
            left, rest = line.split("|", 1)
            pid = left.strip()
            name, dims = _parse_problem_id(pid)
            vals = _parse_kv_block(rest.split("|")[0])
            try:
                swarm = int(vals.get("swarm"))
                c1 = float(vals.get("c1"))
                c2 = float(vals.get("c2"))
                vmax_frac = float(vals.get("vmax_frac"))
            except Exception:
                continue
            res[(name, dims)] = (swarm, c1, c2, vmax_frac)
    return res


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BEST_BBO_CLASSIC_PARAMS = load_best_params_bbo_classic(
    os.path.join(BASE_DIR, "BBO_classic", "results_bbo_classic", "bbo_classic_best_params.txt")
)
BEST_BBO_CLASSIC_MOD_PARAMS = load_best_params_bbo_classic_mod(
    os.path.join(BASE_DIR, "BBO_classic", "results_bbo_classic_modified", "bbo_classic_modified_best_params.txt")
)
BEST_BBO_SINUS_PARAMS = load_best_params_bbo_sin(
    os.path.join(BASE_DIR, "BBO_sinusoidal", "results_bbo_sinusoidal", "bbo_sinusoidal_best_params.txt")
)
BEST_BBO_SINUS_MOD_PARAMS = load_best_params_bbo_sin_mod(
    os.path.join(BASE_DIR, "BBO_sinusoidal", "results_bbo_sinusoidal_modified", "bbo_sinusoidal_modified_best_params.txt")
)
BEST_BBO_MIXED_PARAMS = load_best_params_bbo_mixed(
    os.path.join(BASE_DIR, "BBO_mixed", "results_bbo_mixed", "bbo_mixed_best_params.txt")
)
BEST_BBO_MIXED_MOD_PARAMS = load_best_params_bbo_mixed_mod(
    os.path.join(BASE_DIR, "BBO_mixed", "results_bbo_mixed_modified", "bbo_mixed_modified_best_params.txt")
)
BEST_PSO_PARAMS = load_best_params_pso(
    os.path.join(BASE_DIR, "PSO", "results_pso", "pso_best_params.txt")
)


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
    elif method_key == "classic_mod":
        p = BEST_BBO_CLASSIC_MOD_PARAMS.get(key_pd)
        if p is None:
            p = {
                "pop_size": 50,
                "mutation_start": 0.01,
                "mutation_end": 0.001,
                "elite_count": 2,
                "stagnation_generations": 40,
                "restart_fraction": 0.3,
                "mutation_boost_factor": 5.0,
                "enable_local_search": False,
                "local_search_interval": 20,
                "local_search_count": 2,
                "local_search_steps": 20,
                "local_search_step_start": 0.25,
                "local_search_step_end": 0.02,
            }
    elif method_key == "sinusoidal":
        pop_size, mutation, elites = BEST_BBO_SINUS_PARAMS.get(key_pd, (50, 0.01, 2))
    elif method_key == "sinusoidal_mod":
        p = BEST_BBO_SINUS_MOD_PARAMS.get(key_pd)
        if p is None:
            p = {
                "pop_size": 50,
                "mutation_start": 0.01,
                "mutation_end": 0.001,
                "elite_count": 2,
                "stagnation_generations": 40,
                "restart_fraction": 0.3,
                "mutation_boost_factor": 5.0,
                "enable_local_search": False,
                "local_search_interval": 20,
                "local_search_count": 2,
                "local_search_steps": 20,
                "local_search_step_start": 0.25,
                "local_search_step_end": 0.02,
            }
    elif method_key == "mixed":
        pop_size, mutation, elites, mix_alpha = BEST_BBO_MIXED_PARAMS.get(
            key_pd, (50, 0.01, 2, 0.5)
        )
    elif method_key == "mixed_mod":
        p = BEST_BBO_MIXED_MOD_PARAMS.get(key_pd)
        if p is None:
            p = {
                "pop_size": 50,
                "mutation_start": 0.01,
                "mutation_end": 0.001,
                "elite_count": 2,
                "stagnation_generations": 40,
                "restart_fraction": 0.3,
                "mutation_boost_factor": 5.0,
                "mix_alpha": 0.5,
                "enable_local_search": False,
                "local_search_interval": 20,
                "local_search_count": 2,
                "local_search_steps": 20,
                "local_search_step_start": 0.25,
                "local_search_step_end": 0.02,
            }
    elif method_key == "pso":
        swarm_size, c1, c2, vmax_frac = BEST_PSO_PARAMS.get(
            key_pd, (50, 2.0, 2.0, 0.2)
        )
    else:
        raise ValueError(f"Unknown method_key: {method_key}")

    bounds_list = make_bounds_list(prob.bounds, dims=dims)

    method_title_map = {
        "classic": "Classic BBO",
        "classic_mod": "Classic BBO (mod)",
        "sinusoidal": "Sinusoidal BBO",
        "sinusoidal_mod": "Sinusoidal BBO (mod)",
        "mixed": "Mixed BBO",
        "mixed_mod": "Mixed BBO (mod)",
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
        elif method_key == "classic_mod":
            cfg = BBOConfigClassicMod(
                pop_size=p["pop_size"],
                dims=dims,
                bounds=bounds_list,
                max_generations=g,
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
                random_seed=base_seed,
            )
            algo = ClassicBBO_Modified(cfg, objective=prob.func)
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
        elif method_key == "sinusoidal_mod":
            cfg = BBOConfigSinModified(
                pop_size=p["pop_size"],
                dims=dims,
                bounds=bounds_list,
                max_generations=g,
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
                random_seed=base_seed,
            )
            algo = BBO_Sinusoidal_Modified(cfg, objective=prob.func)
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
        elif method_key == "mixed_mod":
            cfg = BBOConfigMixedModified(
                pop_size=p["pop_size"],
                dims=dims,
                bounds=bounds_list,
                max_generations=g,
                mutation_start=p["mutation_start"],
                mutation_end=p["mutation_end"],
                elite_count=p["elite_count"],
                stagnation_generations=p["stagnation_generations"],
                restart_fraction=p["restart_fraction"],
                mutation_boost_factor=p["mutation_boost_factor"],
                mix_alpha=p["mix_alpha"],
                enable_local_search=p.get("enable_local_search", False),
                local_search_interval=p.get("local_search_interval", 20),
                local_search_count=p.get("local_search_count", 2),
                local_search_steps=p.get("local_search_steps", 20),
                local_search_step_start=p.get("local_search_step_start", 0.25),
                local_search_step_end=p.get("local_search_step_end", 0.02),
                random_seed=base_seed,
            )
            algo = BBO_Mixed_Modified(cfg, objective=prob.func)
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

    valid_dims = {2, 10, 30, 50}
    while True:
        s = input("Введите размерность d (2, 10, 30, 50): ").strip()
        try:
            d = int(s)
        except ValueError:
            print("Ожидается целое число.")
            continue
        if d not in valid_dims:
            print("Некорректное значение d. Допустимы: 2, 10, 30, 50.")
            continue
        break

    problems = get_problems_for_dims(d)
    methods = ["classic", "classic_mod", "sinusoidal", "sinusoidal_mod", "mixed", "mixed_mod", "pso"]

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