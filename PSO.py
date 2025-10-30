"""
Метод роя частиц PSO для задач минимизации

Вариант gbest глобальная версия.
Особенности реализации:
- инерция w линейно уменьшается от w_start до w_end
- когнитивная c1 и социальная c2 составляющие
- ограничение скорости по модулю v_max = vmax_frac * диапазон
- обработка границ позиций через обрезку clip
- элитарность не используется, хранятся личные и глобальные лучшие

Интерфейс совместим по стилю с реализациями BBO.
Комментарии на русском языке без спец символов.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple, Dict, Any
import numpy as np


# -------------------------------
# Конфигурация PSO
# -------------------------------
@dataclass
class PSOConfig:
    swarm_size: int = 50               # число частиц
    dims: int = 10                     # размерность
    bounds: Optional[Sequence[Tuple[float, float]]] = None
    max_generations: int = 200         # число итераций обновления роя
    w_start: float = 0.9               # начальная инерция
    w_end: float = 0.4                 # конечная инерция
    c1: float = 2.0                    # когнитивный коэффициент
    c2: float = 2.0                    # социальный коэффициент
    vmax_frac: float = 0.2             # макс модуль скорости как доля диапазона
    random_seed: Optional[int] = None

    def __post_init__(self):
        assert self.swarm_size >= 2
        if self.bounds is None:
            self.bounds = [(-5.0, 5.0)] * self.dims
        assert len(self.bounds) == self.dims
        assert self.max_generations >= 1
        assert self.vmax_frac > 0


class PSO:
    """Метод роя частиц PSO, глобальная версия gbest, для минимизации."""

    def __init__(self, config: PSOConfig, objective: Callable[[np.ndarray], float]):
        self.cfg = config
        self.objective = objective
        self.rng = np.random.default_rng(config.random_seed)
        self.low = np.array([a for a, _ in self.cfg.bounds], dtype=float)
        self.high = np.array([b for _, b in self.cfg.bounds], dtype=float)
        self.span = self.high - self.low
        self.vmax = self.cfg.vmax_frac * self.span

    # --------------- основной цикл ---------------
    def optimize(self) -> Dict[str, Any]:
        N, n = self.cfg.swarm_size, self.cfg.dims
        # инициализация позиций и скоростей
        X = self.low + self.rng.random((N, n)) * self.span
        V = -self.vmax + self.rng.random((N, n)) * (2.0 * self.vmax)

        # личные лучшие
        fit = self._evaluate(X)
        pbest_pos = X.copy()
        pbest_fit = fit.copy()

        # глобальный лучший
        g_idx = int(np.argmin(pbest_fit))
        gbest_pos = pbest_pos[g_idx].copy()
        gbest_fit = float(pbest_fit[g_idx])

        history_best = [gbest_fit]

        # основной цикл поколений
        for t in range(self.cfg.max_generations):
            w = self._inertia_weight(t)

            # случайные матрицы для когнитивной и социальной частей
            r1 = self.rng.random((N, n))
            r2 = self.rng.random((N, n))

            # обновление скоростей
            cognitive = self.cfg.c1 * r1 * (pbest_pos - X)
            social = self.cfg.c2 * r2 * (gbest_pos - X)
            V = w * V + cognitive + social
            # клампинг скоростей
            V = np.clip(V, -self.vmax, self.vmax)

            # обновление позиций
            X = X + V
            # обработка границ
            X = np.clip(X, self.low, self.high)

            # оценка и обновление лучших
            fit = self._evaluate(X)
            improved = fit < pbest_fit
            if np.any(improved):
                pbest_pos[improved] = X[improved]
                pbest_fit[improved] = fit[improved]

            g_idx = int(np.argmin(pbest_fit))
            if pbest_fit[g_idx] < gbest_fit:
                gbest_fit = float(pbest_fit[g_idx])
                gbest_pos = pbest_pos[g_idx].copy()

            history_best.append(gbest_fit)

        # итог
        return {
            "best_x": gbest_pos.copy(),
            "best_f": float(gbest_fit),
            "history_best_f": history_best,
            "final_positions": X.copy(),
            "final_velocities": V.copy(),
        }

    # --------------- вспомогательные методы ---------------
    def _evaluate(self, X: np.ndarray) -> np.ndarray:
        # векторная попытка
        try:
            vals = self.objective(X)
            vals = np.asarray(vals, dtype=float)
            if vals.shape == (X.shape[0],):
                return vals
        except Exception:
            pass
        # по одной частице
        return np.array([self.objective(ind) for ind in X], dtype=float)

    def _inertia_weight(self, t: int) -> float:
        # линейное уменьшение w от w_start до w_end за max_generations шагов
        T = max(1, self.cfg.max_generations - 1)
        alpha = min(1.0, max(0.0, t / T))
        return self.cfg.w_start + alpha * (self.cfg.w_end - self.cfg.w_start)


# ----------------------- пример использования -----------------------
if __name__ == "__main__":
    # тестовые функции вынесены в отдельный файл
    from test_functions import sphere, rastrigin, ackley

    n = 20
    cfg = PSOConfig(
        swarm_size=50,
        dims=n,
        bounds=[(-5.12, 5.12)] * n,
        max_generations=200,
        w_start=0.9,
        w_end=0.4,
        c1=2.0,
        c2=2.0,
        vmax_frac=0.2,
        random_seed=42,
    )

    algo = PSO(cfg, objective=rastrigin)
    res = algo.optimize()
    print("Best f:", res["best_f"])
    print("Best x first 5 dims:", res["best_x"][:5])