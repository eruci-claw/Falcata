"""CUDA QuantShared64 (high quant_bins), fused vector_leaf, CrossEntropyLean, and Ensemble lean/minmax parity tests."""

import os
import subprocess
import sys

import falcata as flc
import numpy as np
import pytest

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK") != "cuda",
    reason="requires CUDA build and GPU (set TASK=cuda)",
)


def _make_dense_data(n=8192, cols=48, num_targets=4, seed=17):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, cols)).astype(np.float32)
    # Include several zero-heavy (MFB=0) columns to exercise FixHistogram + subtract borrow paths.
    for c in range(0, cols, 6):
        mask = rng.random(n) < 0.75
        X[mask, c] = 0.0
    z = 0.9 * X[:, 0] - 0.7 * X[:, 1] + 0.5 * X[:, 2] * X[:, 3] - 0.3 * X[:, 6]
    p = 1.0 / (1.0 + np.exp(-z))
    y_bin = (rng.random(n) < p).astype(np.float32)
    y_soft = np.clip(0.7 * y_bin + 0.3 * p, 0.0, 1.0).astype(np.float32)
    # Include exact 0.0 and 1.0 labels in cross_entropy
    y_soft[:16] = 0.0
    y_soft[16:32] = 1.0
    y_reg = (z + 0.25 * rng.standard_normal(n)).astype(np.float32)
    Y_vec = np.column_stack(
        [
            (z + 0.2 * (t + 1) * X[:, t + 4] + 0.2 * rng.standard_normal(n)).astype(np.float32)
            for t in range(num_targets)
        ]
    )
    w = rng.uniform(0.25, 3.5, size=n).astype(np.float32)
    init = (0.4 * z).astype(np.float64)
    # Mix extreme margins into init_score to exercise lean fallback guards
    init[:32] = np.linspace(-45.0, 45.0, 32)
    return X, y_bin, y_soft, y_reg, Y_vec, w, init


@_REQUIRES_CUDA
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("use_init", [False, True])
@pytest.mark.parametrize("boost_from_avg", [True, False])
@pytest.mark.parametrize("use_quant", [True, False])
def test_cuda_cross_entropy_lean_bit_exact(weighted, use_init, boost_from_avg, use_quant):
    """CrossEntropyLean must match exact FP64 (gradient_fp64_lean:off) bit-for-bit."""
    X, _, y_soft, _, _, w, init = _make_dense_data(n=4096, cols=24, seed=101)
    base_params = {
        "device_type": "cuda",
        "objective": "cross_entropy",
        "num_leaves": 31,
        "max_depth": 6,
        "min_data_in_leaf": 20,
        "learning_rate": 0.1,
        "colsample_bytree": 0.75,
        "subsample": 0.8,
        "subsample_freq": 1,
        "boost_from_average": boost_from_avg,
        "deterministic": True,
        "force_row_wise": True,
        "verbosity": -1,
        "seed": 42,
    }
    if use_quant:
        base_params["quant_mode"] = "fixedpoint"
    else:
        base_params["use_quantized_grad"] = False

    preds = []
    for lean_flag in ("on", "off"):
        ds = flc.Dataset(
            X,
            label=y_soft,
            weight=w if weighted else None,
            init_score=init if use_init else None,
            free_raw_data=False,
        ).construct()
        params = dict(base_params, cuda_plan=f"auto,gradient_fp64_lean:{lean_flag}")
        bst = flc.train(params, ds, num_boost_round=15)
        preds.append(bst.predict(X, raw_score=True))

    np.testing.assert_array_equal(preds[0], preds[1])


@_REQUIRES_CUDA
@pytest.mark.parametrize("colsample", [1.0, 0.55])
@pytest.mark.parametrize("subsample", [1.0, 0.8])
@pytest.mark.parametrize("weighted", [False, True])
def test_cuda_quant_shared64_regression_parity(colsample, subsample, weighted):
    """High-quant_bins (2048) regression with QuantShared64 matches device_tree:off bit-for-bit."""
    X, _, _, y_reg, _, w, _ = _make_dense_data(n=6000, cols=40, seed=202)
    base_params = {
        "device_type": "cuda",
        "objective": "regression",
        "quant_mode": "fixedpoint",
        "deterministic": True,
        "force_row_wise": True,
        "num_leaves": 31,
        "max_depth": 6,
        "min_data_in_leaf": 10,
        "colsample_bytree": colsample,
        "subsample": subsample,
        "subsample_freq": 1 if subsample < 1.0 else 0,
        "learning_rate": 0.08,
        "verbosity": -1,
        "seed": 7,
    }
    preds = []
    for plan in ("auto", "auto,device_tree:off"):
        ds = flc.Dataset(
            X,
            label=y_reg,
            weight=w if weighted else None,
            free_raw_data=False,
        ).construct()
        bst = flc.train(dict(base_params, cuda_plan=plan), ds, num_boost_round=20)
        preds.append(bst.predict(X))
    np.testing.assert_array_equal(preds[0], preds[1])
    # Sanity check predictions learn the signal accurately
    rmse = float(np.sqrt(np.mean((preds[0] - y_reg) ** 2)))
    assert rmse < float(np.std(y_reg)) * 0.75


@_REQUIRES_CUDA
@pytest.mark.parametrize("num_targets", [2, 3, 4, 5])
@pytest.mark.parametrize("colsample", [1.0, 0.55])
@pytest.mark.parametrize("min_child", [5, 80])
def test_cuda_vector_leaf_fused_quant_shared64_parity(num_targets, colsample, min_child):
    """Fused multi-target vector_leaf quantized construct (smem64 & multi-pass) matches per-leaf fallback bit-for-bit."""
    X, _, _, _, Y_vec, _, _ = _make_dense_data(n=6000, cols=40, num_targets=num_targets, seed=303)
    base_params = {
        "device_type": "cuda",
        "objective": "multi_regression",
        "tree_mode": "vector_leaf",
        "num_class": num_targets,
        "quant_mode": "fixedpoint",
        "deterministic": True,
        "force_row_wise": True,
        "num_leaves": 31,
        "max_depth": 6,
        "min_data_in_leaf": min_child,
        "colsample_bytree": colsample,
        "subsample": 0.8,
        "subsample_freq": 1,
        "learning_rate": 0.08,
        "verbosity": -1,
        "seed": 19,
    }
    ds_params = {"feature_pre_filter": False}
    ds_batched = flc.Dataset(X, label=Y_vec, params=ds_params, free_raw_data=False).construct()
    bst_batched = flc.train(base_params, ds_batched, num_boost_round=20)
    pred_batched = bst_batched.predict(X)

    # Per-leaf path (hybrid:off) must agree bit-for-bit (including small leaves + MFB bins).
    ds_perleaf = flc.Dataset(X, label=Y_vec, params=ds_params, free_raw_data=False).construct()
    bst_perleaf = flc.train(dict(base_params, cuda_plan="auto,hybrid:off"), ds_perleaf, num_boost_round=20)
    pred_perleaf = bst_perleaf.predict(X)

    np.testing.assert_array_equal(pred_batched, pred_perleaf)

    # Also verify low quant_bins (<=256 -> vector_fused_smem32) matches hybrid:off bit-for-bit.
    if num_targets in (3, 4) and colsample == 0.55 and min_child == 5:
        low_params = dict(base_params, num_grad_quant_bins=64)
        ds1 = flc.Dataset(X, label=Y_vec, params=ds_params, free_raw_data=False).construct()
        ds2 = flc.Dataset(X, label=Y_vec, params=ds_params, free_raw_data=False).construct()
        p1 = flc.train(low_params, ds1, num_boost_round=15).predict(X)
        p2 = flc.train(dict(low_params, cuda_plan="auto,hybrid:off"), ds2, num_boost_round=15).predict(X)
        np.testing.assert_array_equal(p1, p2)


@_REQUIRES_CUDA
@pytest.mark.parametrize("objective", ["binary", "cross_entropy", "regression"])
@pytest.mark.parametrize("weighted", [False, True])
def test_cuda_ensemble_lean_and_minmax_fuse_matches_sequential(objective, weighted):
    """CUDAEnsembleTrainer (lean gradients + fused Chunk256 grad_minmax_fuse + QuantShared64) matches sequential train bit-for-bit."""
    X, y_bin, y_soft, y_reg, _, w, init = _make_dense_data(n=5000, cols=32, seed=404)
    y = {"binary": y_bin, "cross_entropy": y_soft, "regression": y_reg}[objective]
    seeds = [42, 43, 44]
    base_params = {
        "device_type": "cuda",
        "objective": objective,
        "quant_mode": "fixedpoint",
        "deterministic": True,
        "force_row_wise": True,
        "num_leaves": 31,
        "max_depth": 6,
        "min_data_in_leaf": 20,
        "colsample_bytree": 0.65,
        "subsample": 0.8,
        "subsample_freq": 1,
        "learning_rate": 0.08,
        "verbosity": -1,
    }
    preds_by_plan = []
    for plan in (
        "auto,gradient_fp64_lean:on,grad_minmax_fuse:on",
        "auto,gradient_fp64_lean:off,grad_minmax_fuse:off",
    ):
        ds_ens = flc.Dataset(
            X,
            label=y,
            weight=w if weighted else None,
            init_score=init if objective != "regression" else None,
            free_raw_data=False,
        ).construct()
        ens = flc.Ensemble(dict(base_params, cuda_plan=plan), members=[{"seed": s} for s in seeds], num_boost_round=18)
        ens.fit(ds_ens)
        preds_by_plan.append([b.predict(X, raw_score=True) for b in ens.boosters_])

    for idx in range(len(seeds)):
        np.testing.assert_array_equal(preds_by_plan[0][idx], preds_by_plan[1][idx])


def _probe_diag_kernels():
    X, _, _, y_reg, Y_vec, _, _ = _make_dense_data(n=4096, cols=32, num_targets=4, seed=505)
    base = {
        "device_type": "cuda",
        "quant_mode": "fixedpoint",
        "deterministic": True,
        "force_row_wise": True,
        "num_leaves": 31,
        "max_depth": 6,
        "min_data_in_leaf": 20,
        "colsample_bytree": 0.6,
        "verbosity": 1,
        "seed": 42,
    }
    ds_reg = flc.Dataset(X, label=y_reg, free_raw_data=False).construct()
    flc.train(dict(base, objective="regression"), ds_reg, num_boost_round=3)
    ds_vec = flc.Dataset(X, label=Y_vec, free_raw_data=False).construct()
    flc.train(dict(base, objective="multi_regression", tree_mode="vector_leaf", num_class=4), ds_vec, num_boost_round=3)


@_REQUIRES_CUDA
def test_cuda_quant_shared64_and_vector_fused_diag():
    """FALCATA_DEBUG=diag confirms QuantShared64 (row_batch_smem64) and vector_fused_smem64 engage."""
    child = "import runpy, sys; runpy.run_path(sys.argv[1])['_probe_diag_kernels']()"
    res = subprocess.run(
        [sys.executable, "-c", child, __file__],
        env=dict(os.environ, FALCATA_DEBUG="diag"),
        capture_output=True,
        text=True,
        check=False,
    )
    out = res.stdout + "\n" + res.stderr
    assert res.returncode == 0, out
    assert "smem64" in out, out
    assert "vector_fused_smem64" in out, out
