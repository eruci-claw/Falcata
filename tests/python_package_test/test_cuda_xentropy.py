"""CUDA cross_entropy objective and metric parity tests."""

import os

import falcata as flc
import numpy as np
import pytest

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK") != "cuda",
    reason="requires CUDA build and GPU (set TASK=cuda)",
)


def _xent_numpy(y, p, w=None):
    eps = 1.0e-12
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    loss = -(y * np.log(np.maximum(p, eps)) + (1.0 - y) * np.log(np.maximum(1.0 - p, eps)))
    if w is None:
        return float(np.mean(loss))
    w = np.asarray(w, dtype=np.float64)
    return float(np.sum(loss * w) / np.sum(w))


def _make_soft_data(n=4096, cols=16, seed=11):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, cols)).astype(np.float32)
    z = 0.8 * X[:, 0] - 0.6 * X[:, 1] + 0.4 * X[:, 2] * X[:, 3]
    p_true = 1.0 / (1.0 + np.exp(-z))
    y_hard = (rng.random(n) < p_true).astype(np.float32)
    y_soft = (0.75 * y_hard + 0.25 * p_true).astype(np.float32)
    w = rng.uniform(0.5, 4.0, size=n).astype(np.float32)
    init = (0.5 * z + 0.1 * rng.standard_normal(n)).astype(np.float64)
    return X, y_soft, y_hard, w, init


@_REQUIRES_CUDA
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("use_init", [False, True])
@pytest.mark.parametrize("boost_from_avg", [True, False])
def test_cuda_cross_entropy_matches_cpu_nonquant(weighted, use_init, boost_from_avg, capfd):
    X, y_soft, y_hard, w, init = _make_soft_data(n=3000, cols=12, seed=42)
    n_val = 600
    params_base = {
        "objective": "cross_entropy",
        "metric": ["cross_entropy", "binary_logloss"],
        "num_leaves": 15,
        "max_depth": 5,
        "min_data_in_leaf": 20,
        "learning_rate": 0.05,
        "boost_from_average": boost_from_avg,
        "deterministic": True,
        "seed": 7,
        "verbose": 0,
    }

    preds = {}
    evals = {}
    for dev in ("cpu", "cuda"):
        p = {**params_base, "device_type": dev}
        if dev == "cuda":
            p["quant_mode"] = "none"
        dtr = flc.Dataset(
            X[n_val:],
            label=y_soft[n_val:],
            weight=w[n_val:] if weighted else None,
            init_score=init[n_val:] if use_init else None,
            params=p,
            free_raw_data=False,
        )
        dva = flc.Dataset(
            X[:n_val],
            label=y_hard[:n_val],
            weight=w[:n_val] if weighted else None,
            init_score=init[:n_val] if use_init else None,
            reference=dtr,
            params=p,
            free_raw_data=False,
        )
        hist = {}
        bst = flc.train(
            p,
            dtr,
            num_boost_round=25,
            valid_sets=[dtr, dva],
            valid_names=["tr", "va"],
            callbacks=[flc.record_evaluation(hist)],
        )
        preds[dev] = bst.predict(X[:n_val], raw_score=True)
        evals[dev] = hist

    out = capfd.readouterr()
    assert "not implemented in cuda version" not in (out.out + out.err)
    np.testing.assert_allclose(preds["cuda"], preds["cpu"], rtol=1e-4, atol=1e-4)

    # Verify GPU cross_entropy metric matches NumPy on both soft train and hard valid labels
    p_va = 1.0 / (1.0 + np.exp(-(preds["cuda"] + (init[:n_val] if use_init else 0.0))))
    exp_va_xent = _xent_numpy(y_hard[:n_val], p_va, w[:n_val] if weighted else None)
    assert evals["cuda"]["va"]["cross_entropy"][-1] == pytest.approx(exp_va_xent, rel=1e-6, abs=1e-7)
    assert evals["cuda"]["tr"]["cross_entropy"][-1] == pytest.approx(
        evals["cpu"]["tr"]["cross_entropy"][-1], rel=1e-4, abs=1e-4
    )


@_REQUIRES_CUDA
@pytest.mark.parametrize("quant_mode", ["fixedpoint", "stochastic"])
def test_cuda_cross_entropy_quantized_and_bagging(quant_mode, capfd):
    X, y_soft, y_hard, w, init = _make_soft_data(n=5000, cols=20, seed=99)
    n_val = 1000
    params = {
        "device_type": "cuda",
        "quant_mode": quant_mode,
        "objective": "cross_entropy",
        "metric": ["cross_entropy", "binary_logloss"],
        "num_leaves": 31,
        "max_depth": 6,
        "min_data_in_leaf": 25,
        "learning_rate": 0.03,
        "bagging_fraction": 0.65,
        "bagging_freq": 1,
        "feature_fraction": 0.8,
        "boost_from_average": False,
        "deterministic": True,
        "seed": 13,
        "verbose": 0,
    }
    dtr = flc.Dataset(X[n_val:], label=y_soft[n_val:], weight=w[n_val:], init_score=init[n_val:], params=params)
    dva = flc.Dataset(
        X[:n_val], label=y_hard[:n_val], weight=w[:n_val], init_score=init[:n_val], reference=dtr, params=params
    )
    hist = {}
    bst = flc.train(
        params,
        dtr,
        num_boost_round=40,
        valid_sets=[dva],
        valid_names=["va"],
        callbacks=[flc.record_evaluation(hist)],
    )
    out = capfd.readouterr()
    assert "not implemented in cuda version" not in (out.out + out.err)
    assert hist["va"]["cross_entropy"][-1] < hist["va"]["cross_entropy"][0]
    raw = bst.predict(X[:n_val], raw_score=True)
    prob = 1.0 / (1.0 + np.exp(-(raw + init[:n_val])))
    assert hist["va"]["cross_entropy"][-1] == pytest.approx(
        _xent_numpy(y_hard[:n_val], prob, w[:n_val]), rel=1e-6, abs=1e-7
    )


@_REQUIRES_CUDA
def test_cuda_cross_entropy_extreme_init_scores():
    """Exercise score <= -37.0 and score >= +37.0 branches on CUDA without NaN/Inf."""
    X, y_soft, _, w, _ = _make_soft_data(n=1024, cols=8, seed=17)
    init = np.zeros(len(y_soft), dtype=np.float64)
    init[:200] = -45.0
    init[200:400] = 45.0
    params = {
        "device_type": "cuda",
        "quant_mode": "none",
        "objective": "cross_entropy",
        "metric": "cross_entropy",
        "num_leaves": 7,
        "boost_from_average": False,
        "verbose": -1,
        "seed": 3,
    }
    dtr = flc.Dataset(X, label=y_soft, weight=w, init_score=init, params=params)
    bst = flc.train(params, dtr, num_boost_round=10)
    pred = bst.predict(X, raw_score=True)
    assert np.isfinite(pred).all()
