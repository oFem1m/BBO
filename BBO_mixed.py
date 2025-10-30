"""
Алгоритм биогеографической оптимизации со смешанной миграцией частичная иммиграция

Смешивание линейной и синусоидальной кривых миграции по рангам r = 1..N
  lambda_mix = alpha * lambda_linear + (1 - alpha) * lambda_sinus
где
  lambda_linear = r / (N + 1)
  lambda_sinus = 0.5 * (1 - cos(pi * r / N))
mu = 1 - lambda_mix

Минимизация: fitness(x) = f(x), меньше означает лучше
Комментарии на русском языке ASCII only
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple, Dict, Any
import numpy as np
from test_functions import sphere, rastrigin, ackley


# -------------------------------
# Конфигурация алгоритма
# -------------------------------
@dataclass
class BBOConfig:
    pop_size: int = 50              # размер популяции
    dims: int = 10                  # размерность задачи
    bounds: Optional[Sequence[Tuple[float, float]]] = None  # границы по координатам
    max_generations: int = 200      # число поколений
    mutation_rate: float = 0.01     # вероятность мутации для каждого признака
    elite_count: int = 2            # число элитных особей
    random_seed: Optional[int] = None
    forbid_self_donation: bool = True  # запрещать самодонорство
    mix_alpha: float = 0.5          # доля линейной миграции в смеси [0,1]

    def __post_init__(self):
        assert self.pop_size >= 2
        assert 0 <= self.mutation_rate <= 1
        assert 0 <= self.elite_count < self.pop_size
        assert 0.0 <= self.mix_alpha <= 1.0
        if self.bounds is None:
            self.bounds = [(-5.0, 5.0)] * self.dims
        assert len(self.bounds) == self.dims


class BBO_Mixed:
    """BBO со смешанной миграцией. Частичная иммиграция, рулеточный отбор донора, элитарность."""

    def __init__(self, config: BBOConfig, objective: Callable[[np.ndarray], float]):
        self.cfg = config
        self.objective = objective
        self.rng = np.random.default_rng(config.random_seed)
        self.low = np.array([a for a, _ in self.cfg.bounds], dtype=float)
        self.high = np.array([b for _, b in self.cfg.bounds], dtype=float)
        self.span = self.high - self.low

    # ---------------- core API ----------------
    def optimize(self) -> Dict[str, Any]:
        # инициализация популяции и оценка
        X = self._init_population()
        fitness = self._evaluate_population(X)
        hist_best = []

        for gen in range(self.cfg.max_generations):
            # сортировка по возрастанию функции цели
            order = np.argsort(fitness)
            X, fitness = X[order], fitness[order]
            hist_best.append(float(fitness[0]))

            # вычисляем смешанные скорости миграции по рангам
            lambdas, mus = self._mixed_migration_rates(self.cfg.pop_size, self.cfg.mix_alpha)
            # сопоставляем лучшим большие ранги: в X лучшие стоят первыми
            lambdas_sorted = lambdas[::-1]
            mus_sorted = mus[::-1]

            # рулетка по lambda для выбора донора
            donor_probs = lambdas_sorted / lambdas_sorted.sum()
            donor_cdf = np.cumsum(donor_probs)

            Z = X.copy()

            # частичная иммиграция и мутация кроме элитных особей
            for k in range(self.cfg.elite_count, self.cfg.pop_size):
                # иммиграция по признакам
                imm_flags = self.rng.random(self.cfg.dims) < mus_sorted[k]
                if imm_flags.any():
                    for s in np.where(imm_flags)[0]:
                        j = self._roulette_select(donor_cdf)
                        if self.cfg.forbid_self_donation and j == k:
                            # один перезапуск рулетки чтобы снизить самодонорство
                            j = self._roulette_select(donor_cdf)
                        Z[k, s] = X[j, s]

                # мутация по признакам
                mut_flags = self.rng.random(self.cfg.dims) < self.cfg.mutation_rate
                if mut_flags.any():
                    Z[k, mut_flags] = self.low[mut_flags] + self.rng.random(mut_flags.sum()) * self.span[mut_flags]

            # оценка новой популяции
            Z = self._clip(Z)
            fit_Z = self._evaluate_population(Z)

            # элитарность
            if self.cfg.elite_count > 0:
                elites_X = X[: self.cfg.elite_count]
                elites_f = fitness[: self.cfg.elite_count]
                worst_idx = np.argsort(fit_Z)[-self.cfg.elite_count:]
                Z[worst_idx] = elites_X
                fit_Z[worst_idx] = elites_f

            X, fitness = Z, fit_Z

        # финальная сортировка и возврат результатов
        order = np.argsort(fitness)
        X, fitness = X[order], fitness[order]
        return {
            "best_x": X[0].copy(),
            "best_f": float(fitness[0]),
            "history_best_f": hist_best,
            "final_population": X.copy(),
            "final_fitness": fitness.copy(),
        }

    # --------------- вспомогательные функции ---------------
    def _init_population(self) -> np.ndarray:
        return self.low + self.rng.random((self.cfg.pop_size, self.cfg.dims)) * self.span

    def _clip(self, X: np.ndarray) -> np.ndarray:
        return np.clip(X, self.low, self.high)

    def _evaluate_population(self, X: np.ndarray) -> np.ndarray:
        # попытка векторной оценки, затем по одной особи
        try:
            vals = self.objective(X)
            vals = np.asarray(vals, dtype=float)
            if vals.shape == (X.shape[0],):
                return vals
        except Exception:
            pass
        return np.array([self.objective(ind) for ind in X], dtype=float)

    @staticmethod
    def _mixed_migration_rates(N: int, alpha: float):
        # r идет от 1 до N, где 1 худший, N лучший
        r = np.arange(1, N + 1, dtype=float)
        lambda_linear = r / (N + 1.0)
        lambda_sinus = 0.5 * (1.0 - np.cos(np.pi * r / N))
        lambdas = alpha * lambda_linear + (1.0 - alpha) * lambda_sinus
        mus = 1.0 - lambdas
        return lambdas, mus

    def _roulette_select(self, cdf: np.ndarray) -> int:
        u = self.rng.random()
        return int(np.searchsorted(cdf, u, side="left"))


if __name__ == "__main__":
    # пример использования на функции Растригина размерности 20
    n = 20
    cfg = BBOConfig(
        pop_size=50,
        dims=n,
        bounds=[(-5.12, 5.12)] * n,
        max_generations=100,
        mutation_rate=0.01,
        elite_count=2,
        random_seed=123,
        mix_alpha=0.5,  # 0 значит чисто синус, 1 значит чисто линейная кривая
    )

    algo = BBO_Mixed(cfg, objective=rastrigin)
    res = algo.optimize()
    print("Best f:", res["best_f"])
    print("Best x first 5 dims:", res["best_x"][:5])