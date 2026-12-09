from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error
from sklearn.model_selection import train_test_split

from .mask import fixed_route_density_padding, topk_mask
from .paillier import PaillierKeypair


def aggregate_inversion_attack(
    X_train: np.ndarray,
    X_test: np.ndarray,
    w: np.ndarray,
    mask: np.ndarray,
    epsilon: float = 0.10,
) -> dict:
    """Evaluate aggregate inversion with a public-only control.

    The attacker may know public (unencrypted) features and model weights, and may
    observe S_high (or derive it from final Score and known S_low).  Two Ridge
    attackers are compared:

    1) public-only: predicts each hidden feature from public features only;
    2) aggregate+public: additionally receives S_high.

    Hidden targets are standardized with TRAIN-set mean/std before computing ASR
    and MAE.  Thus ``epsilon`` is measured in standard-deviation units and is
    comparable across heterogeneous datasets/features.  The incremental leakage
    attributable to S_high is the difference between these two attackers, rather
    than raw predictability from correlated public features.
    """
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score

    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    w = np.asarray(w, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    H = np.flatnonzero(mask & (np.abs(w) > 1e-12))
    P = np.flatnonzero(~mask)
    if len(H) == 0:
        return {
            "aggregate_size": 0, "direct_recovery_ratio": 0.0,
            "ridge_asr": np.nan, "ridge_mae": np.nan,
            "public_only_asr": np.nan, "public_only_mae": np.nan,
            "aggregate_r2": np.nan, "public_only_r2": np.nan,
            "aggregate_asr_gain": np.nan, "aggregate_mae_reduction": np.nan,
            "mean_sub_asr": np.nan, "mean_sub_mae": np.nan,
            "skipped_constant_targets": 0,
        }

    S_train = X_train[:, H] @ w[H]
    S_test = X_test[:, H] @ w[H]
    direct_ratio = 1.0 if len(H) == 1 else 0.0

    # Standardize S_high from training statistics to avoid scale artifacts in Ridge.
    s_mu = float(np.mean(S_train))
    s_sd = float(np.std(S_train))
    if s_sd < 1e-12:
        s_sd = 1.0
    S_train_z = (S_train - s_mu) / s_sd
    S_test_z = (S_test - s_mu) / s_sd

    pub_train = X_train[:, P] if len(P) else np.empty((len(X_train), 0))
    pub_test = X_test[:, P] if len(P) else np.empty((len(X_test), 0))
    A_train = np.column_stack([S_train_z, pub_train])
    A_test = np.column_stack([S_test_z, pub_test])

    agg_errors = []
    public_errors = []
    mean_errors = []
    agg_true_all = []
    agg_pred_all = []
    public_pred_all = []
    skipped = 0

    for j in H:
        mu = float(np.mean(X_train[:, j]))
        sd = float(np.std(X_train[:, j]))
        if sd < 1e-10:
            skipped += 1
            continue
        ytr = (X_train[:, j] - mu) / sd
        yte = (X_test[:, j] - mu) / sd

        # Mean-substitution baseline is exactly zero in standardized target space.
        pred_mean = np.zeros_like(yte)

        if len(H) == 1:
            # Algebraically exact recovery when only one non-zero weighted hidden
            # feature contributes to S_high.
            pred_orig = S_test / w[j]
            pred_agg = (pred_orig - mu) / sd
        else:
            agg_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            agg_model.fit(A_train, ytr)
            pred_agg = agg_model.predict(A_test)

        # Public-only control. If no public columns exist, the best Ridge-style
        # predictor under squared loss is the train mean -> zero after standardization.
        if pub_train.shape[1] == 0:
            pred_pub = np.zeros_like(yte)
        else:
            pub_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            pub_model.fit(pub_train, ytr)
            pred_pub = pub_model.predict(pub_test)

        agg_errors.extend(np.abs(pred_agg - yte).tolist())
        public_errors.extend(np.abs(pred_pub - yte).tolist())
        mean_errors.extend(np.abs(pred_mean - yte).tolist())
        agg_true_all.extend(yte.tolist())
        agg_pred_all.extend(pred_agg.tolist())
        public_pred_all.extend(pred_pub.tolist())

    if not agg_errors:
        return {
            "aggregate_size": int(len(H)), "direct_recovery_ratio": float(direct_ratio),
            "ridge_asr": np.nan, "ridge_mae": np.nan,
            "public_only_asr": np.nan, "public_only_mae": np.nan,
            "aggregate_r2": np.nan, "public_only_r2": np.nan,
            "aggregate_asr_gain": np.nan, "aggregate_mae_reduction": np.nan,
            "mean_sub_asr": np.nan, "mean_sub_mae": np.nan,
            "skipped_constant_targets": int(skipped),
        }

    agg_errors = np.asarray(agg_errors)
    public_errors = np.asarray(public_errors)
    mean_errors = np.asarray(mean_errors)
    true_all = np.asarray(agg_true_all)
    agg_pred_all = np.asarray(agg_pred_all)
    public_pred_all = np.asarray(public_pred_all)

    agg_asr = float(np.mean(agg_errors <= epsilon))
    pub_asr = float(np.mean(public_errors <= epsilon))
    agg_mae = float(np.mean(agg_errors))
    pub_mae = float(np.mean(public_errors))

    return {
        "aggregate_size": int(len(H)),
        "direct_recovery_ratio": float(direct_ratio),
        # Backward-compatible names: now standardized aggregate+public metrics.
        "ridge_asr": agg_asr,
        "ridge_mae": agg_mae,
        "public_only_asr": pub_asr,
        "public_only_mae": pub_mae,
        "aggregate_r2": float(r2_score(true_all, agg_pred_all)),
        "public_only_r2": float(r2_score(true_all, public_pred_all)),
        "aggregate_asr_gain": float(agg_asr - pub_asr),
        "aggregate_mae_reduction": float(pub_mae - agg_mae),
        "mean_sub_asr": float(np.mean(mean_errors <= epsilon)),
        "mean_sub_mae": float(np.mean(mean_errors)),
        "skipped_constant_targets": int(skipped),
    }


def sensitivity_level_inference(
    true_high_mask: np.ndarray,
    selected_mask: np.ndarray,
    trials: int = 1000,
    seed: int = 42,
) -> dict:
    """Leakage abstraction for original-feature sensitivity inference.

    Raw route exposes which original fields are encrypted, so `selected_mask` is a
    direct attacker signal. Protected route randomizes/minimizes field-slot mapping;
    an attacker that cannot map slots back to original fields falls back to the prior.
    We report balanced accuracy to avoid class-imbalance inflation.
    """
    y = np.asarray(true_high_mask, dtype=int)
    raw_pred = np.asarray(selected_mask, dtype=int)
    raw_bacc = float(balanced_accuracy_score(y, raw_pred))

    rng = np.random.default_rng(seed)
    p = float(np.mean(raw_pred))
    vals = []
    for _ in range(trials):
        pred = (rng.random(len(y)) < p).astype(int)
        vals.append(balanced_accuracy_score(y, pred))
    return {
        "raw_mask_bacc": raw_bacc,
        "protected_route_bacc": float(np.mean(vals)),
    }


def zero_inference_attack(
    values: np.ndarray,
    keypair: PaillierKeypair,
    max_points: int = 1200,
    seed: int = 42,
) -> dict:
    """Compare explicit ZeroToken leakage with randomized Enc(0).

    Secure-Zero ciphertext attacker only receives cheap ciphertext metadata
    (bit length and low residues), then a classifier attempts zero/nonzero inference.
    """
    vals = np.asarray(values, dtype=np.int64).reshape(-1)
    if len(vals) > max_points:
        rng = np.random.default_rng(seed)
        vals = vals[rng.choice(len(vals), max_points, replace=False)]
    y = (vals == 0).astype(int)
    if len(np.unique(y)) < 2:
        return {"raw_zero_bacc": np.nan, "secure_zero_bacc": np.nan, "zero_rate": float(y.mean())}

    raw_pred = y.copy()  # explicit token is a perfect zero oracle
    raw_bacc = float(balanced_accuracy_score(y, raw_pred))

    feats = []
    for m in vals:
        c = keypair.public.encrypt(int(m))
        feats.append([c.bit_length(), c % 65537, c % 104729, c & 0xFFFF])
    feats = np.asarray(feats, dtype=float)
    Xtr, Xte, ytr, yte = train_test_split(
        feats, y, test_size=0.35, random_state=seed, stratify=y
    )
    clf = RandomForestClassifier(
        n_estimators=200, max_depth=6, random_state=seed, class_weight="balanced"
    )
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    return {
        "raw_zero_bacc": raw_bacc,
        "secure_zero_bacc": float(balanced_accuracy_score(yte, pred)),
        "zero_rate": float(y.mean()),
    }


def density_inference_attack(
    R: np.ndarray,
    n_batches: int = 300,
    budget_low: float = 0.20,
    budget_high: float = 0.50,
    seed: int = 42,
) -> dict:
    """Estimate real encryption density from public route density.

    Raw route reveals density exactly. Protected route uses fixed-width/fixed-density
    dummy padding in this RQ4 simulation. A regressor is trained on observed metadata.
    """
    rng = np.random.default_rng(seed)
    d = len(R)
    true_density = []
    raw_obs = []
    protected_obs = []
    protected_width = []
    for _ in range(n_batches):
        ratio = float(rng.uniform(budget_low, budget_high))
        k = max(1, int(np.ceil(ratio * d)))
        mask = topk_mask(R, k)
        td = float(mask.mean())
        width, target_k, od = fixed_route_density_padding(mask)
        true_density.append(td)
        raw_obs.append(td)
        protected_obs.append(od)
        protected_width.append(width)

    y = np.asarray(true_density)
    raw_pred = np.asarray(raw_obs)
    raw_mae = float(mean_absolute_error(y, raw_pred))
    raw_asr = float(np.mean(np.abs(y - raw_pred) <= 0.05))

    X = np.column_stack([protected_obs, protected_width])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.35, random_state=seed)
    reg = RandomForestRegressor(n_estimators=200, max_depth=5, random_state=seed)
    reg.fit(Xtr, ytr)
    pred = reg.predict(Xte)

    # Prior-only attacker: predicts the training-set mean density and ignores route metadata.
    # If protected-route performance is close to this baseline, the published metadata
    # contributes little additional density information beyond the prior distribution.
    prior_pred = np.full_like(yte, float(np.mean(ytr)), dtype=float)
    return {
        "raw_density_mae": raw_mae,
        "raw_density_asr_005": raw_asr,
        "protected_density_mae": float(mean_absolute_error(yte, pred)),
        "protected_density_asr_005": float(np.mean(np.abs(yte - pred) <= 0.05)),
        "prior_density_mae": float(mean_absolute_error(yte, prior_pred)),
        "prior_density_asr_005": float(np.mean(np.abs(yte - prior_pred) <= 0.05)),
    }
