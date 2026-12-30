#!/usr/bin/env python3
"""Refit the installed cost coefficients of Table S3.1 with differential evolution and compare them with those in use.

The O&M coefficients come from `mine_energy.models.lithium.fit_om_cost_model`.
"""
import json

import numpy as np
import pandas as pd
from pymoo.algorithms.soo.nonconvex.de import DE
from pymoo.core.problem import ElementwiseProblem
from pymoo.optimize import minimize
from pymoo.termination.ftol import MultiObjectiveSpaceTermination
from pymoo.termination.robust import RobustTermination

from mine_energy.config import SHARED_DATA_DIR

NAMES = ("A", "B", "C_inf", "F", "H", "E")


class BatteryCost(ElementwiseProblem):
    def __init__(self, hours, power_mw, cost):
        super().__init__(n_var=6, n_obj=1, xl=np.array([0., .001, 0., .1, -.005, -2000.]), xu=np.array([500., 10., 500., 50., .005, 2000.]))
        self.hours, self.power_mw, self.cost = hours, power_mw, cost

    def _evaluate(self, x, out, *args, **kwargs):
        a, b, c_inf, f, h, e = x
        fit = a / (self.hours + b) + c_inf + e / (np.log(self.power_mw) + f) + h * self.hours**2
        out["F"] = np.sqrt(np.mean((self.cost - fit) ** 2))


def main():
    data = pd.read_csv(SHARED_DATA_DIR / "LFP_Costs_2023.csv")
    problem = BatteryCost(*(data[c].to_numpy(float) for c in ("Duration (hr)", "Power Rating (MW)", "Installed Cost ($/kWh)")))
    stop = RobustTermination(MultiObjectiveSpaceTermination(tol=0.0025, n_skip=5), period=50)
    result = minimize(problem, DE(pop_size=50, variant="DE/rand/1/bin", CR=0.9, F=0.8), stop, seed=1)
    stored = json.loads((SHARED_DATA_DIR / "lithium_installed_model.json").read_text())["installed_cost_model"]
    print(f"{'':6}{'refit':>16}{'in use':>16}")
    for name, value in zip((*NAMES, "RMSE"), (*result.X, result.F[0])):
        print(f"{name:6}{value:16.8g}{stored[name]:16.8g}")


if __name__ == "__main__":
    main()
