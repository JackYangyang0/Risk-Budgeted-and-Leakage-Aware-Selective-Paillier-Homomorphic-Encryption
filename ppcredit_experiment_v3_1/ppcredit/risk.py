from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class RiskProfile:
    L: np.ndarray
    W: np.ndarray
    C: np.ndarray
    R: np.ndarray
    high_mask: np.ndarray


def _group_risk(d: int, groups: list[list[int]]) -> np.ndarray:
    counts = np.zeros(d, dtype=float)
    for grp in groups:
        for j in grp:
            if 0 <= j < d:
                counts[j] += 1.0
    if counts.max() == 0:
        return counts
    return counts / counts.max()


def domain_sensitivity(dataset: str, d: int) -> tuple[np.ndarray, np.ndarray]:
    """Researcher-defined experimental sensitivity priors, not UCI ground truth.

    Levels use a 1..5 scale. Combination risk C is based on participation in
    plausible multi-feature inference groups and normalized to [0, 1].
    """
    dataset = dataset.lower()
    if dataset == "german":
        # Attribute1..Attribute20 in UCI order.
        L = np.array([
            5, 3, 5, 3, 5, 5, 4, 3, 4, 4,
            2, 5, 4, 3, 4, 4, 4, 3, 3, 4,
        ], dtype=float)
        groups = [
            [0, 2, 4, 5],       # checking/credit history/amount/savings
            [6, 8, 12, 16],     # employment/personal status/age/job
            [4, 11, 14],        # amount/property/housing
            [4, 6, 7, 15, 16],  # financial burden/employment/credits/job
        ]
    elif dataset == "default":
        # UCI X1..X23: limit, demographics, repayment status, bills, payments.
        L = np.array(
            [5, 4, 3, 3, 4]
            + [5] * 6
            + [5] * 6
            + [5] * 6,
            dtype=float,
        )
        groups = [
            [0] + list(range(5, 11)) + list(range(11, 17)) + list(range(17, 23)),
            [1, 2, 3, 4],
            list(range(5, 11)) + list(range(11, 17)),
            list(range(11, 17)) + list(range(17, 23)),
        ]
    else:
        L = np.full(d, 3.0, dtype=float)
        groups = []

    if len(L) != d:
        raise ValueError(
            f"预定义密级长度 {len(L)} 与数据特征数 {d} 不一致。"
            "请检查 UCI 数据版本或在 risk.py 中更新 domain_sensitivity。"
        )
    C = _group_risk(d, groups)
    return L, C


def build_risk_profile(
    dataset: str,
    model_weights: np.ndarray,
    alpha: float = 0.45,
    beta: float = 0.35,
    gamma: float = 0.20,
    high_level: float = 4.0,
) -> RiskProfile:
    if not np.isclose(alpha + beta + gamma, 1.0):
        raise ValueError("alpha + beta + gamma must equal 1")
    w = np.asarray(model_weights, dtype=float)
    d = len(w)
    L, C = domain_sensitivity(dataset, d)
    L01 = (L - 1.0) / 4.0
    absw = np.abs(w)
    W01 = absw / (absw.max() + 1e-12)
    R = alpha * L01 + beta * W01 + gamma * C
    return RiskProfile(
        L=L,
        W=W01,
        C=C,
        R=R,
        high_mask=L >= high_level,
    )


def risk_coverage(mask: np.ndarray, R: np.ndarray) -> float:
    mask = np.asarray(mask, dtype=bool)
    R = np.asarray(R, dtype=float)
    denom = float(R.sum())
    return float(R[mask].sum() / denom) if denom > 0 else 0.0
