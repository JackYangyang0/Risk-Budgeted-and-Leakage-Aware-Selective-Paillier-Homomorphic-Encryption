from __future__ import annotations

import math
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


class InfeasiblePolicyError(RuntimeError):
    """The stated budget or coverage rules admit no field set."""


def topk_mask(R: np.ndarray, k: int) -> np.ndarray:
    d = len(R)
    k = max(0, min(int(k), d))
    mask = np.zeros(d, dtype=bool)
    if k:
        idx = np.argsort(-np.asarray(R))[:k]
        mask[idx] = True
    return mask


def threshold_mask(R: np.ndarray, encrypt_ratio: float) -> np.ndarray:
    """Fixed-ratio heuristic baseline: encrypt top ceil(ratio*d) risk features."""
    k = max(1, int(math.ceil(len(R) * encrypt_ratio)))
    return topk_mask(R, k)



def threshold_budget_mask(R: np.ndarray, costs: np.ndarray, budget_ratio: float) -> np.ndarray:
    """Budget-feasible threshold/prefix baseline.

    Sort features by descending risk R and take the longest risk-ranked prefix whose
    cumulative cost stays within the same budget B used by the optimization methods.
    Unlike greedy_budget_mask, once the next highest-risk feature would exceed B,
    this baseline stops rather than skipping it and considering lower-risk fields.
    This preserves the spirit of a simple threshold/rank rule while making the
    comparison cost-fair.
    """
    R = np.asarray(R, dtype=float)
    costs = np.asarray(costs, dtype=float)
    B = float(costs.sum() * budget_ratio)
    order = np.argsort(-R)
    used = 0.0
    mask = np.zeros(len(R), dtype=bool)
    for j in order:
        c = float(costs[j])
        if used + c <= B + 1e-12:
            mask[j] = True
            used += c
        else:
            break
    return mask


def optimize_risk_budget_mask(
    R: np.ndarray,
    costs: np.ndarray,
    budget_ratio: float,
) -> np.ndarray:
    """Exact cost-budget risk maximization without extra security constraints."""
    R = np.asarray(R, dtype=float)
    costs = np.asarray(costs, dtype=float)
    d = len(R)
    if len(costs) != d:
        raise ValueError("R/costs length mismatch")
    B = float(costs.sum() * budget_ratio)

    constraints = LinearConstraint(
        costs.reshape(1, -1),
        lb=np.array([-np.inf], dtype=float),
        ub=np.array([B], dtype=float),
    )
    result = milp(
        c=-R,
        integrality=np.ones(d, dtype=int),
        bounds=Bounds(np.zeros(d), np.ones(d)),
        constraints=constraints,
        options={"time_limit": 30.0, "mip_rel_gap": 0.0},
    )
    if result.x is None or not result.success:
        raise RuntimeError(f"risk-budget optimization failed: {result.message}")
    return np.asarray(result.x > 0.5, dtype=bool)

def estimate_feature_costs(
    weights: np.ndarray,
    w_scale: int = 1000,
    eval_weight: float = 1.0,
) -> np.ndarray:
    """Deterministic per-feature Paillier cost proxy.

    A selected feature pays a common encryption/storage cost plus a homomorphic
    scalar-multiplication cost that grows with the exponent bit length.  For the
    implementation in paillier.py, scalar multiplication is modular exponentiation
    by the fixed-point integer weight, so log2(|w_q|+1) is a reasonable public cost
    proxy.  Costs are normalized to [1, 1+eval_weight].

    This avoids the degenerate all-costs-equal case where budget optimization simply
    collapses to top-k selection.  It is an analytical proxy, not a claim that exact
    wall-clock time is linear in this value; RQ1/RQ2 still measure real runtime.
    """
    wq = np.abs(np.rint(np.asarray(weights, dtype=float) * int(w_scale))).astype(np.int64)
    bits = np.log2(wq.astype(float) + 1.0)
    mx = float(bits.max(initial=0.0))
    norm = bits / mx if mx > 0 else np.zeros_like(bits)
    return 1.0 + float(eval_weight) * norm


def cost_usage_ratio(mask: np.ndarray, costs: np.ndarray) -> float:
    mask = np.asarray(mask, dtype=bool)
    costs = np.asarray(costs, dtype=float)
    denom = float(costs.sum())
    return float(costs[mask].sum() / denom) if denom > 0 else 0.0


def greedy_budget_mask(R: np.ndarray, costs: np.ndarray, budget_ratio: float) -> np.ndarray:
    """Simple heuristic baseline: visit fields by descending R and fit if affordable."""
    R = np.asarray(R, dtype=float)
    costs = np.asarray(costs, dtype=float)
    B = float(costs.sum() * budget_ratio)
    order = np.argsort(-R)
    used = 0.0
    mask = np.zeros(len(R), dtype=bool)
    for j in order:
        c = float(costs[j])
        if used + c <= B + 1e-12:
            mask[j] = True
            used += c
    return mask


def optimize_budget_mask(
    R: np.ndarray,
    costs: np.ndarray,
    budget_ratio: float,
    high_mask: np.ndarray,
    nonzero_weight_mask: np.ndarray,
    k_min: int = 3,
    high_coverage_eta: float = 0.50,
) -> np.ndarray:
    """Exact binary optimization via scipy.optimize.milp.

    max sum(E_j R_j)
    s.t. sum(E_j Cost_j) <= B
         sum(E_j High_j) >= ceil(eta * #High)
         sum(E_j NonZeroWeight_j) >= k_min
         E_j in {0,1}
    """
    R = np.asarray(R, dtype=float)
    costs = np.asarray(costs, dtype=float)
    high_mask = np.asarray(high_mask, dtype=float)
    nz = np.asarray(nonzero_weight_mask, dtype=float)
    d = len(R)
    if not (len(costs) == len(high_mask) == len(nz) == d):
        raise ValueError("R/costs/high_mask/nonzero_weight_mask length mismatch")
    B = float(costs.sum() * budget_ratio)
    required_high = int(math.ceil(high_coverage_eta * high_mask.sum()))

    A = np.vstack([costs, high_mask, nz])
    if k_min > int(nz.sum()):
        raise InfeasiblePolicyError("Policy infeasible: fewer active encoded weights than k_min")
    lb = np.array([-np.inf, required_high, k_min], dtype=float)
    ub = np.array([B, np.inf, np.inf], dtype=float)
    constraints = LinearConstraint(A, lb=lb, ub=ub)
    result = milp(
        c=-R,
        integrality=np.ones(d, dtype=int),
        bounds=Bounds(np.zeros(d), np.ones(d)),
        constraints=constraints,
        options={"time_limit": 30.0, "mip_rel_gap": 0.0},
    )
    if result.status == 2:
        raise InfeasiblePolicyError(f"Policy infeasible: {result.message}")
    if result.x is None or not result.success:
        raise RuntimeError(f"Policy optimization did not finish: {result.message}")
    return np.asarray(result.x > 0.5, dtype=bool)


def fixed_route_density_padding(
    true_mask: np.ndarray,
    route_width_factor: float = 1.5,
    target_density: float = 0.70,
) -> tuple[int, int, float]:
    """High-security density hiding abstraction.

    Return fixed route width, fixed public encrypted-slot count and observed density.
    Real encrypted slots are mixed with dummy encrypted/plain slots. This function is
    used by RQ4 leakage simulation; the main scorer does not pay this cost by default.
    """
    d = len(true_mask)
    k = int(np.asarray(true_mask, dtype=bool).sum())
    width = max(d, int(math.ceil(d * route_width_factor)))
    target_k = int(math.ceil(width * target_density))
    if k > target_k:
        target_k = k
    if target_k > width:
        width = target_k
    return width, target_k, target_k / width
