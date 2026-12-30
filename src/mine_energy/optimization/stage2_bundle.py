"""Stage 1 bundle loader, integer repair operator, and lightweight convergence callback for Stage 2.

Abstracted out of `stage2.py` so the core optimization formulation stays clean and focused.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pymoo.core.callback import Callback
from pymoo.core.problem import Problem
from pymoo.core.repair import Repair

from mine_energy.economics import MONTH_ABBR, MONTHS_ORDERED
from mine_energy.models.lithium import POWER_STEP_MW


# ===========================================================================
# 1. Stage 1 Artifact Container (Wind, Solar, Geothermal Unit Specs)
# ===========================================================================


@dataclass(frozen=True)
class Stage1Bundle:
    """Loaded Stage 1 unit technology artifacts (`optimized_turbine`, `unit_panel`, `test_geo_ideal`)."""

    wind_annual_kwh: float
    wind_monthly_kwh: np.ndarray
    wind_monthly_dict: dict[str, float]
    wind_capex_usd: float
    wind_om_usd: float
    wind_intensity_g_kwh: float

    pv_annual_kwh: float
    pv_monthly_kwh: np.ndarray
    pv_monthly_dict: dict[str, float]
    pv_capex_usd: float
    pv_om_usd: float
    pv_intensity_g_kwh: float

    geo_annual_kwh: float
    geo_monthly_kwh: np.ndarray
    geo_net_kw: np.ndarray
    geo_capex_usd: float
    geo_om_usd: float
    geo_intensity_g_kwh: float

    @classmethod
    def from_dir(cls, stage1_dir: Path) -> "Stage1Bundle":
        """Load wind turbine, 1 m^2 PV panel, and geothermal ORC JSONs from `stage1_dir`."""
        w = json.loads((stage1_dir / "optimized_turbine.json").read_text(encoding="utf-8"))
        s = json.loads((stage1_dir / "unit_panel.json").read_text(encoding="utf-8"))
        g = json.loads((stage1_dir / "test_geo_ideal.json").read_text(encoding="utf-8"))

        return cls.from_payloads(w, s, g)

    @classmethod
    def from_payloads(cls, w: dict, s: dict, g: dict) -> "Stage1Bundle":
        wind_monthly_dict = {m: float(w["Monthly Energy (kWh)"][m]) for m in MONTHS_ORDERED}
        pv_raw = s["Monthly Energy Output (kWh)"]
        pv_monthly_dict = {
            m: float(pv_raw[m] if m in pv_raw else pv_raw[MONTH_ABBR[i]])
            for i, m in enumerate(MONTHS_ORDERED, start=1)
        }
        geo_prof = sorted(g["monthly_profile"], key=lambda row: int(row["month"]))

        return cls(
            wind_annual_kwh=float(w["Annual Energy (kWh)"]),
            wind_monthly_kwh=np.array([wind_monthly_dict[m] for m in MONTHS_ORDERED], dtype=float),
            wind_monthly_dict=wind_monthly_dict,
            wind_capex_usd=float(w["Initial Capital Cost (USD)"]),
            wind_om_usd=float(w["Annual Cost (USD/year)"]),
            wind_intensity_g_kwh=float(w["Emissions Intensity (g CO2e/kWh)"]),
            pv_annual_kwh=float(s["Annual Energy Output (kWh)"]),
            pv_monthly_kwh=np.array([pv_monthly_dict[m] for m in MONTHS_ORDERED], dtype=float),
            pv_monthly_dict=pv_monthly_dict,
            pv_capex_usd=float(s["Initial Capital Cost (USD)"]),
            pv_om_usd=float(s["Annual O&M Cost (USD/year)"]),
            pv_intensity_g_kwh=float(s["Emissions Intensity (g CO2e/kWh)"]),
            geo_annual_kwh=float(g["annual_generation"]),
            geo_monthly_kwh=np.array([float(r["monthly_kwh"]) for r in geo_prof], dtype=float),
            geo_net_kw=np.array([float(r["net_kW"]) for r in geo_prof], dtype=float),
            geo_capex_usd=float(g["capex"]),
            geo_om_usd=float(g["operations_maintenance"]),
            geo_intensity_g_kwh=float(g["Emissions Intensity (g CO2e/kWh)"]),
        )


# ===========================================================================
# 2. Evolutionary Operators (Integer Repair & Lightweight Convergence Tracker)
# ===========================================================================


class IntegerColumnsRepair(Repair):
    """Pymoo repair operator rounding designated integer and discrete-step columns.

    With `types_per_technology=2`, each technology keeps its original total unit limit and
    every pair of types has one ordering, so the same portfolio has one encoding. `storage_col` is the
    battery power column (MW), followed by its duration, which is reset when there is no battery.
    """

    def __init__(
        self,
        int_cols: tuple[int, ...] = (0, 2),
        step_cols: dict[int, float] | None = None,
        types_per_technology: int | None = 1,
        storage_col: int | None = None,
    ) -> None:
        super().__init__()
        self.storage_col = storage_col
        self.types_per_technology = types_per_technology
        self.int_cols = int_cols
        self.step_cols: dict[int, float] = dict(step_cols or {})
        if storage_col is not None:
            self.step_cols[storage_col] = POWER_STEP_MW

    def _do(self, problem: Problem, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        xp = np.array(X, dtype=float, copy=True)
        for col in self.int_cols:
            xp[:, col] = np.clip(np.rint(xp[:, col]), problem.xl[col], problem.xu[col])
        for col, step in self.step_cols.items():
            if step > 0.0:
                xp[:, col] = np.clip(np.rint(xp[:, col] / step) * step, problem.xl[col], problem.xu[col])
        # Snap sub-1 m^2 SBX/PM floating-point dust on pv_km2 to exact 0.0
        pv = problem.pv_col if self.types_per_technology is None else self.types_per_technology
        if self.types_per_technology is None:
            # Apportion over-limit fleets proportionally by largest remainders.
            # Feasible integer vectors pass through unchanged, including all
            # combinations with three or more distinct designs.
            for start, stop in ((0, pv), (pv + 1, problem.smr_col)):
                counts = xp[:, start:stop]
                limit = int(problem.xu[start])
                totals = counts.sum(axis=1)
                over = totals > limit
                if np.any(over):
                    quotas = counts[over] * limit / totals[over, None]
                    whole = np.floor(quotas)
                    order = np.argsort(whole - quotas, axis=1, kind="stable")
                    rank = np.argsort(order, axis=1)
                    counts[over] = whole + (rank < limit - whole.sum(axis=1, keepdims=True))
        if xp.shape[1] > 1:
            xp[xp[:, pv] < 1.0e-6, pv] = 0.0
        if self.storage_col is not None:
            xp[xp[:, self.storage_col] == 0.0, self.storage_col + 1] = problem.xl[self.storage_col + 1]
        if self.types_per_technology == 2:
            # Columns: [n_wind (2), pv, n_geo (2), smr, wind design (2), geo design (2)]
            for n1, n2, j1, j2 in ((0, 1, 6, 7), (3, 4, 8, 9)):
                xp[:, n2] = np.minimum(xp[:, n2], problem.xu[n1] - xp[:, n1])
                same = xp[:, j1] == xp[:, j2]
                xp[same, n1] += xp[same, n2]
                xp[same, n2] = 0.0
                both = (xp[:, n1] > 0) & (xp[:, n2] > 0)
                swap = ((xp[:, n1] == 0) & (xp[:, n2] > 0)) | (both & (xp[:, j1] > xp[:, j2]))
                xp[np.ix_(swap, (n1, n2, j1, j2))] = xp[np.ix_(swap, (n2, n1, j2, j1))]
        return xp


class _BestSoFarCallback(Callback):
    """Lightweight per-generation feasible best-so-far tracker (avoids storing 12k pop copies)."""

    def __init__(self, directory=None, started=None, budget_seconds=None) -> None:
        super().__init__()
        if budget_seconds is not None and (directory is None or budget_seconds <= 0):
            raise ValueError("A positive wall budget requires a checkpoint directory")
        self.directory = directory
        self.started = time.perf_counter() if started is None else started
        self.budget_seconds = budget_seconds
        self.previous = None
        self.previous_x = None
        self.timed_result = None
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)

        self.running = np.array([np.inf, np.inf, np.inf], dtype=float)
        self.gens: list[int] = []
        self.rows: list[np.ndarray] = []

    def notify(self, algorithm: Any) -> None:
        pop = algorithm.pop
        f_mat = pop.get("F")
        cv = pop.get("CV")
        if f_mat is not None and len(f_mat) > 0:
            feas = (cv.reshape(-1) <= 1e-9) if cv is not None else np.ones(len(f_mat), dtype=bool)
            if np.any(feas):
                self.running = np.minimum(self.running, np.min(f_mat[feas], axis=0))
        if self.directory is not None:
            elapsed = time.perf_counter() - self.started
            gen = algorithm.n_gen
            front = algorithm.opt
            feasible_front = front.get("F")[front.get("FEAS").ravel()]
            current = (gen, algorithm.evaluator.n_eval, elapsed, feasible_front.copy())
            # A generation that crosses the deadline cannot count towards the timed front.
            expired = self.budget_seconds is not None and elapsed > self.budget_seconds
            if expired:
                if self.previous is None:
                    self.previous = (0, 0, 0., np.empty((0, algorithm.problem.n_obj)))
                    self.previous_x = np.empty((0, algorithm.problem.n_var))
                self.save(self.previous)
                self.timed_result = (self.previous_x, self.previous[3])
                algorithm.termination.terminate()
                algorithm.termination.update(algorithm)
                return
            if (gen & (gen - 1)) == 0 or gen % 100 == 0 or algorithm.termination.has_terminated():
                self.save(current)
            if self.budget_seconds is not None:
                self.previous_x = front.get("X")[front.get("FEAS").ravel()].copy()
            self.previous = current
        self.gens.append(len(self.gens) + 1)
        self.rows.append(self.running.copy())

    def save(self, state):
        gen, evaluations, elapsed, front = state
        np.savez_compressed(self.directory / f"gen_{gen:07d}.npz", generation=gen,
                            n_eval=evaluations, seconds=elapsed, F=front)

    def to_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        return np.array(self.gens, dtype=int), np.vstack(self.rows)
