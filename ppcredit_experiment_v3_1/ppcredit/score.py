from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import time
import numpy as np
from sklearn.metrics import roc_auc_score

from .paillier import PaillierKeypair, RandomFactorPool


@dataclass
class ScoreMetrics:
    method: str
    n_samples: int
    n_features: int
    encrypted_features: int
    encrypted_ratio: float
    key_bits: int
    x_scale: int
    w_scale: int
    pool_precompute_s: float
    online_encrypt_s: float
    homomorphic_eval_s: float
    decrypt_s: float
    online_total_s: float
    end_to_end_s: float
    auc: float
    max_abs_score_error: float
    mean_abs_score_error: float

    def to_dict(self):
        return asdict(self)


def quantize(X: np.ndarray, w: np.ndarray, x_scale: int, w_scale: int):
    Xq = np.rint(np.asarray(X) * x_scale).astype(np.int64)
    wq = np.rint(np.asarray(w) * w_scale).astype(np.int64)
    return Xq, wq


def score_mixed_paillier(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    intercept: float,
    mask: np.ndarray,
    keypair: PaillierKeypair,
    method_name: str,
    key_bits: int,
    x_scale: int = 1000,
    w_scale: int = 1000,
    use_pool: bool = True,
    pool_buffer: float = 1.15,
    use_crt: bool = True,
    secure_zero: bool = True,
) -> tuple[ScoreMetrics, np.ndarray]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    w = np.asarray(w, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    Xq, wq = quantize(X, w, x_scale, w_scale)
    high = np.flatnonzero(mask & (wq != 0))
    low = np.flatnonzero(~mask & (wq != 0))
    n = len(Xq)

    # Offline random factor preparation. One factor per encrypted matrix element.
    pool = None
    pre_t0 = time.perf_counter()
    if use_pool and len(high):
        need = int(math.ceil(n * len(high) * pool_buffer))
        pool = RandomFactorPool(keypair.public, need)
    pool_pre = time.perf_counter() - pre_t0

    encrypted_rows: list[list[int | None]] = []
    enc_t0 = time.perf_counter()
    for i in range(n):
        row = []
        for j in high:
            m = int(Xq[i, j])
            if m == 0 and not secure_zero:
                row.append(None)  # explicit ZeroToken; faster but observable
            else:
                rf = pool.pop() if pool is not None else None
                row.append(keypair.public.encrypt(m, r_factor=rf))
        encrypted_rows.append(row)
    enc_s = time.perf_counter() - enc_t0

    eval_t0 = time.perf_counter()
    low_scores = Xq[:, low] @ wq[low] if len(low) else np.zeros(n, dtype=np.int64)
    high_ciphertexts: list[int | None] = []
    for i in range(n):
        acc = 1
        has_term = False
        for pos, j in enumerate(high):
            c = encrypted_rows[i][pos]
            if c is None:
                continue
            term = keypair.public.scalar_mul(c, int(wq[j]))
            acc = keypair.public.add(acc, term)
            has_term = True
        high_ciphertexts.append(acc if has_term else None)
    eval_s = time.perf_counter() - eval_t0

    dec_t0 = time.perf_counter()
    high_scores = np.zeros(n, dtype=object)
    for i, c in enumerate(high_ciphertexts):
        if c is not None:
            high_scores[i] = keypair.private.decrypt(c, use_crt=use_crt)
        else:
            high_scores[i] = 0
    dec_s = time.perf_counter() - dec_t0

    denom = float(x_scale * w_scale)
    protected_linear = (np.asarray(low_scores, dtype=object) + high_scores).astype(float) / denom
    protected_linear += float(intercept)
    plain_linear = X @ w + float(intercept)
    errors = np.abs(protected_linear - plain_linear)
    auc = float(roc_auc_score(y, protected_linear))

    online_total = enc_s + eval_s + dec_s
    metrics = ScoreMetrics(
        method=method_name,
        n_samples=n,
        n_features=X.shape[1],
        encrypted_features=int(mask.sum()),
        encrypted_ratio=float(mask.mean()),
        key_bits=int(key_bits),
        x_scale=int(x_scale),
        w_scale=int(w_scale),
        pool_precompute_s=float(pool_pre),
        online_encrypt_s=float(enc_s),
        homomorphic_eval_s=float(eval_s),
        decrypt_s=float(dec_s),
        online_total_s=float(online_total),
        end_to_end_s=float(online_total + pool_pre),
        auc=auc,
        max_abs_score_error=float(errors.max(initial=0.0)),
        mean_abs_score_error=float(errors.mean() if len(errors) else 0.0),
    )
    return metrics, protected_linear
