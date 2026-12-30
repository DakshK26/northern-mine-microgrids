"""Polling-based social acceptance and disagreement metric (socio-political screening proxy).

Framework note (Wustenhagen, Wolsink & Burer 2007, Energy Policy 35(5):2683-2691):
  National public-opinion weights capture first-order socio-political acceptance across
  technologies; local Northern/Indigenous community acceptance additionally hinges on FPIC,
  equity ownership, procedural justice, and regional energy reliability (see the social
  cases in `mine_energy.analysis.sensitivity`).
"""

from __future__ import annotations

from numba import njit

# ---------------------------------------------------------------------------
# Public Acceptance Polling Weights (fraction in [0, 1])
# Sources:
#   - Wind, solar, nuclear (Oct 5-10, 2023, build-new capacity frame, n=2,000, +/-2.5%):
#     Ipsos Public Affairs Canada
#     https://www.ipsos.com/en-ca/over-half-canadians-support-using-nuclear-energy-to-generate-electricity
#   - Geothermal (Fall 2013 Leger Quebec survey, 67% hydrothermal; drops to 56% if EGS stimulation):
#     Friser, Malo, Raymond & Blessent (2025), Springer LNE Vol. 67, pp. 119-140:
#     https://link.springer.com/chapter/10.1007/978-3-031-81920-9_7
#   - Diesel (Nov 29-Dec 4, 2024, n=2,700, +/-1.89%): 53% support fossil phase-out -> 1 - 0.53 = 0.47
#     (36% direct oppose + 11% unsure):
#     Environmental Defence / Abacus Data (December 2024)
#     https://environmentaldefence.ca/wp-content/uploads/2024/12/Environmental-Defence-Polling-Results-Abacus-Data-December-2024.pdf
# ---------------------------------------------------------------------------

ACCEPTANCE: dict[str, float] = {
    "wind": 0.86,     # Ipsos Canada (Oct 2023)
    "solar": 0.90,    # Ipsos Canada (Oct 2023)
    "geo": 0.67,      # Quebec hydrothermal survey (Friser et al. 2025; 56% if EGS)
    "nuclear": 0.51,  # Ipsos Canada (Oct 2023, build-new nuclear capacity)
    "diesel": 0.47,   # Abacus Data / Environmental Defence (Dec 2024: 1 - 0.53 phase-out support)
}


@njit
def disagreement_percent(total_acceptance_weighted_kwh: float, total_annual_kwh: float) -> float:
    """Return social disagreement percentage (0..100, minimized)."""
    if total_annual_kwh <= 0.0:
        return 100.0
    a_portfolio = total_acceptance_weighted_kwh / total_annual_kwh
    return (1.0 - a_portfolio) * 100.0
