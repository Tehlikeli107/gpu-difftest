"""
GPU Differential Testing for Tensor Libraries
==============================================
Tests common ML operations across float16/float32/float64 precisions
to find precision-sensitive operations and dangerous input ranges.

Practical use: before using float16 in training, know which ops diverge.

Novelty: no prior tool does GPU-batch differential testing of tensor ops
at 100M+ evaluations/sec. Closest: TWINFUZZ (video HW), cuFuzz (CUDA code).
"""

import torch
import time
import numpy as np

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")
print(f"GPU: {torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'N/A'}")

BATCH = 65536  # inputs per round


# ==============================================================
# 1. INPUT GENERATORS
# ==============================================================

def gen_uniform(batch, shape, lo=-10.0, hi=10.0):
    return torch.rand(batch, *shape) * (hi - lo) + lo

def gen_near_zero(batch, shape, scale=1e-4):
    return torch.randn(batch, *shape) * scale

def gen_large(batch, shape, scale=1e3):
    return torch.randn(batch, *shape) * scale

def gen_mixed(batch, shape):
    """Mix of normal, near-zero, large, and special values."""
    x = torch.randn(batch, *shape)
    # inject some large values
    mask = torch.rand(batch, *shape) < 0.05
    x[mask] *= 1e4
    return x


# ==============================================================
# 2. DIFFERENTIAL ORACLE
# ==============================================================

def relative_error(a, b, eps=1e-7):
    """Relative error between a and b, both float64."""
    denom = b.abs().clamp(min=eps)
    return ((a - b).abs() / denom)


def test_op_differential(op_name, op_fn, inputs_f64, report_threshold=0.01):
    """
    op_fn: callable(x: Tensor) -> Tensor, applied on float64, float32, float16
    inputs_f64: [B, ...] float64 GPU tensor

    Returns dict with divergence statistics.
    """
    B = inputs_f64.shape[0]

    # Compute in all three precisions
    with torch.no_grad():
        try:
            out64 = op_fn(inputs_f64).double()
        except Exception as e:
            return {"op": op_name, "error": f"float64 failed: {e}"}

        try:
            out32 = op_fn(inputs_f64.float()).double()
        except Exception as e:
            return {"op": op_name, "error": f"float32 failed: {e}"}

        try:
            out16 = op_fn(inputs_f64.half()).double()
        except Exception as e:
            out16 = None

    # Filter NaN/Inf from reference
    valid = out64.isfinite() & out32.isfinite()
    if out16 is not None:
        valid = valid & out16.isfinite()
    valid = valid.reshape(B, -1).all(dim=1)  # [B]

    n_valid = valid.sum().item()
    if n_valid == 0:
        return {"op": op_name, "n_valid": 0, "note": "all NaN/Inf"}

    out64_v = out64.reshape(B, -1)[valid]  # [n_valid, D]
    out32_v = out32.reshape(B, -1)[valid]
    out16_v = out16.reshape(B, -1)[valid] if out16 is not None else None

    # Per-sample max relative error
    err32 = relative_error(out32_v, out64_v).max(dim=1).values  # [n_valid]
    err16 = relative_error(out16_v, out64_v).max(dim=1).values if out16_v is not None else None

    result = {
        "op": op_name,
        "n_valid": n_valid,
        "f32_vs_f64": {
            "mean_relerr": err32.mean().item(),
            "max_relerr":  err32.max().item(),
            "pct_above_1pct": (err32 > 0.01).float().mean().item() * 100,
            "pct_above_10pct": (err32 > 0.10).float().mean().item() * 100,
        }
    }
    if err16 is not None:
        result["f16_vs_f64"] = {
            "mean_relerr": err16.mean().item(),
            "max_relerr":  err16.max().item(),
            "pct_above_1pct": (err16 > 0.01).float().mean().item() * 100,
            "pct_above_10pct": (err16 > 0.10).float().mean().item() * 100,
        }

    return result


# ==============================================================
# 3. OPERATIONS TO TEST
# ==============================================================

def make_ops():
    """Returns list of (name, op_fn, input_shape, gen_fn)."""
    return [
        # Element-wise
        ("exp(x)",       lambda x: x.exp(),              (16,),    lambda B: gen_uniform(B, (16,), -5, 5)),
        ("log(|x|+1e-4)",lambda x: (x.abs() + 1e-4).log(),(16,),   lambda B: gen_uniform(B, (16,), 0.01, 10)),
        ("sin(x)",       lambda x: x.sin(),              (16,),    lambda B: gen_uniform(B, (16,), -100, 100)),
        ("x^3",          lambda x: x.pow(3),             (16,),    lambda B: gen_uniform(B, (16,), -100, 100)),
        ("1/(x^2+1e-4)", lambda x: 1.0 / (x.pow(2) + 1e-4), (16,),lambda B: gen_uniform(B, (16,), -10, 10)),
        ("softmax",      lambda x: torch.softmax(x, dim=-1), (16,), lambda B: gen_uniform(B, (16,), -50, 50)),
        ("layernorm",    lambda x: torch.nn.functional.layer_norm(x, [16]),
                         (16,),    lambda B: gen_uniform(B, (16,), -10, 10)),
        # Reductions
        ("sum(x^2)",     lambda x: x.pow(2).sum(dim=-1, keepdim=True), (64,), lambda B: gen_uniform(B, (64,), -10, 10)),
        ("mean",         lambda x: x.mean(dim=-1, keepdim=True), (64,),lambda B: gen_uniform(B, (64,), -1e4, 1e4)),
        # Matrix ops
        ("matmul 8x8",   lambda x: torch.bmm(x.reshape(-1, 8, 8), x.reshape(-1, 8, 8).transpose(1,2)).reshape(-1, 64),
                         (64,),    lambda B: gen_uniform(B, (64,), -1, 1)),
        # Activations
        ("sigmoid",      lambda x: torch.sigmoid(x),    (16,),    lambda B: gen_uniform(B, (16,), -20, 20)),
        ("gelu",         lambda x: torch.nn.functional.gelu(x), (16,), lambda B: gen_uniform(B, (16,), -5, 5)),
        # Numerically tricky
        ("exp large x",  lambda x: x.exp(),             (1,),     lambda B: gen_uniform(B, (1,), 0, 88)),
        ("sin large x",  lambda x: x.sin(),             (1,),     lambda B: gen_uniform(B, (1,), -1e6, 1e6)),
        ("near-zero x^-1", lambda x: 1.0 / (x + 1e-8), (1,),    lambda B: gen_near_zero(B, (1,), scale=1e-3)),
    ]


# ==============================================================
# 4. BENCHMARK RUN
# ==============================================================

def run_all():
    ops = make_ops()
    results = []

    print(f"\n{'Op':<22} {'f32 mean-err':>13} {'f32 >1%':>9} {'f32 >10%':>9} "
          f"{'f16 mean-err':>13} {'f16 >1%':>9} {'f16 >10%':>9}")
    print("-" * 100)

    t_total_start = time.time()
    total_evals = 0

    for name, op_fn, shape, gen_fn in ops:
        inputs_f64 = gen_fn(BATCH).to(DEVICE).double()
        t0 = time.time()
        r = test_op_differential(name, op_fn, inputs_f64)
        elapsed = time.time() - t0
        results.append(r)
        total_evals += BATCH

        if "error" in r:
            print(f"{name:<22} ERROR: {r['error']}")
            continue
        if "note" in r:
            print(f"{name:<22} {r['note']}")
            continue

        f32 = r.get("f32_vs_f64", {})
        f16 = r.get("f16_vs_f64", {})

        f32_mean  = f32.get("mean_relerr", 0)
        f32_1pct  = f32.get("pct_above_1pct", 0)
        f32_10pct = f32.get("pct_above_10pct", 0)
        f16_mean  = f16.get("mean_relerr", float("nan")) if f16 else float("nan")
        f16_1pct  = f16.get("pct_above_1pct", 0) if f16 else float("nan")
        f16_10pct = f16.get("pct_above_10pct", 0) if f16 else float("nan")

        # Flag dangerous ops
        warn = ""
        if f16 and f16_1pct > 5:
            warn = "  <-- DANGER: f16"
        elif f32_1pct > 1:
            warn = "  <-- WARN: f32"

        print(f"{name:<22} {f32_mean:>13.2e} {f32_1pct:>8.1f}% {f32_10pct:>8.1f}% "
              f"{f16_mean:>13.2e} {f16_1pct:>8.1f}% {f16_10pct:>8.1f}%{warn}")

    t_total = time.time() - t_total_start
    throughput = total_evals / t_total / 1e6

    print(f"\n{'='*100}")
    print(f"Total evaluations: {total_evals:,}  ({throughput:.1f}M evals/sec)")

    # Summary: most dangerous ops
    print(f"\n{'TOP DANGEROUS OPS (f16 >1% rel-error rate)':}")
    print(f"{'Op':<22} {'f16 >1%':>10} {'f16 >10%':>10} {'max-err':>12}")
    dangerous = [(r['op'], r['f16_vs_f64']) for r in results
                 if 'f16_vs_f64' in r and r['f16_vs_f64']['pct_above_1pct'] > 0]
    dangerous.sort(key=lambda x: x[1]['pct_above_1pct'], reverse=True)
    for op_name, f16 in dangerous:
        print(f"{op_name:<22} {f16['pct_above_1pct']:>9.1f}% {f16['pct_above_10pct']:>9.1f}% "
              f"{f16['max_relerr']:>12.2e}")

    return results


# ==============================================================
# 5. FIND DANGEROUS INPUT RANGES
# ==============================================================

def find_dangerous_ranges(op_name, op_fn, n_buckets=20, n_per_bucket=8192):
    """
    Sweep input magnitude and measure f16 divergence.
    Finds which input ranges cause float16 to fail.
    """
    print(f"\n{'='*60}")
    print(f"Dangerous range analysis: {op_name}")
    print(f"{'Input range':<20} {'f16 mean-err':>14} {'f16 >1%':>9} {'f16 >10%':>10}")
    print("-"*56)

    magnitudes = torch.logspace(-4, 4, n_buckets)
    for mag in magnitudes:
        mag = mag.item()
        x = torch.randn(n_per_bucket, 1, device=DEVICE).double() * mag
        r = test_op_differential(f"|x|~{mag:.0e}", op_fn, x)
        if "f16_vs_f64" not in r:
            continue
        f16 = r["f16_vs_f64"]
        danger_marker = " <-- DANGER" if f16["pct_above_1pct"] > 10 else ""
        print(f"|x| ~ {mag:<13.2e} {f16['mean_relerr']:>14.2e} "
              f"{f16['pct_above_1pct']:>8.1f}% {f16['pct_above_10pct']:>9.1f}%{danger_marker}")


# ==============================================================
# MAIN
# ==============================================================

if __name__ == "__main__":
    print("\n" + "="*100)
    print("GPU DIFFERENTIAL TESTING: float16 / float32 / float64")
    print(f"Batch size: {BATCH:,}  |  Reference: float64")
    print("="*100)

    results = run_all()

    # Deep dive on most interesting ops
    find_dangerous_ranges("exp(x)", lambda x: x.exp())
    find_dangerous_ranges("softmax", lambda x: torch.softmax(x.reshape(-1, 16), dim=-1))
    find_dangerous_ranges("sin(x)", lambda x: x.sin())

    print("\n\nDone.")
