"""Smoke-check a rebuilt batched Prop extension without a model or FlashAttention.

Run from the repository root with CUDA-enabled PyTorch and the extension installed:
    python -B tests/check_santa_prop_cuda.py

This checks batching, preallocated-cache strides, the scalar entry point for the
first sequence, and a constant-value attention invariant. It does not reproduce
Table 3 or establish general numerical accuracy or speed. The small cases use
four tiles to isolate the restored batch/valid_len interface.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys

try:
    import torch
except ImportError as exc:
    raise SystemExit(
        "PyTorch is not installed in this Python environment. "
        "Activate the environment used to build santa_prop_batch_cuda."
    ) from exc


def check_tensor(out: torch.Tensor, reference: torch.Tensor) -> None:
    if out.shape != reference.shape:
        raise AssertionError(f"Wrong output shape: {out.shape}; expected {reference.shape}")
    if out.dtype != reference.dtype or out.device != reference.device:
        raise AssertionError("Output dtype/device does not match the query")
    if not out.is_contiguous() or not torch.isfinite(out).all().item():
        raise AssertionError("Output must be contiguous and finite")


def check_case(module, backend_cls, *, dtype, batch_size, mode, block_n, valid_len):
    heads, kv_heads, head_dim = 8, 2, 128
    storage_len = valid_len + 73
    device = torch.device("cuda", torch.cuda.current_device())
    seed, samples = 1690, 128
    q = torch.randn(batch_size, heads, head_dim, device=device, dtype=dtype) * 0.25
    k = torch.randn(batch_size, storage_len, kv_heads, head_dim, device=device, dtype=dtype) * 0.25
    v = torch.randn_like(k)
    # Reading unused cache rows must not affect the output, including batch > 1.
    k[:, valid_len:] = float("nan")
    v[:, valid_len:] = float("nan")

    backend = backend_cls(S=samples, seed=seed, block_n=block_n)
    out_padded = backend.decode(q, k, v, valid_len=valid_len)
    torch.cuda.synchronize()
    check_tensor(out_padded, q)
    info = backend.info()
    if info["actual_mode"] != "batch" or not info["supports_true_batch_decode"]:
        raise AssertionError(f"Expected native batched dispatch; got {info}")

    out_compact = backend.decode(
        q, k[:, :valid_len].contiguous(), v[:, :valid_len].contiguous(),
        valid_len=valid_len,
    )
    torch.cuda.synchronize()
    check_tensor(out_compact, q)
    # Independent atomic accumulations can differ in their final low bits.
    rtol, atol = ((2e-2, 2e-3) if dtype == torch.bfloat16 else (3e-3, 3e-4))
    torch.testing.assert_close(out_padded, out_compact, rtol=rtol, atol=atol)

    # The RNG hashes b*H+h, so scalar calls with the same seed match b=0 only.
    out_scalar = module.decode_systematic_scalar(
        q[0].contiguous(), k[0], v[0], samples,
        seed=seed, block_n=block_n, want_vrows=False, valid_len=valid_len,
    )[0]
    torch.cuda.synchronize()
    check_tensor(out_scalar, q[0])
    torch.testing.assert_close(out_padded[0], out_scalar, rtol=rtol, atol=atol)

    # With zero logits and constant V along the live sequence, every sampled
    # row has the same value. Distinct batch/KV-head values expose index mixups.
    constants = (
        torch.arange(1, batch_size * kv_heads + 1, device=device, dtype=torch.float32)
        .reshape(batch_size, kv_heads, 1)
        .div(8)
        .to(dtype)
        .expand(batch_size, kv_heads, head_dim)
    )
    v_constant = torch.full_like(v, float("nan"))
    v_constant[:, :valid_len] = constants[:, None]
    out_constant = backend.decode(torch.zeros_like(q), k, v_constant, valid_len=valid_len)
    torch.cuda.synchronize()
    check_tensor(out_constant, q)
    expected = constants.repeat_interleave(heads // kv_heads, dim=1)
    torch.testing.assert_close(out_constant, expected, rtol=0, atol=2e-3)

    max_delta = (out_padded.float() - out_compact.float()).abs().max().item()
    print(
        f"PASS dtype={dtype} batch={batch_size} pass1={mode} "
        f"valid_len={valid_len} storage_len={storage_len} "
        f"actual_mode={info['actual_mode']} max_padding_delta={max_delta:.6g}"
    )


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; this is a GPU check and was not run.")
    try:
        module = importlib.import_module("santa_prop_batch_cuda")
    except ImportError as exc:
        raise SystemExit(
            "Cannot import santa_prop_batch_cuda. Build/install the restored "
            "extension in this Python environment first."
        ) from exc
    entries = ("decode_systematic_batched", "decode_systematic_scalar")
    for name in entries:
        if not callable(getattr(module, name, None)):
            raise SystemExit(
                f"Missing {name}: an older extension may still be installed. "
                f"Imported module: {getattr(module, '__file__', '<unknown>')}"
            )
    print(f"Python: {sys.executable}")
    print(f"PyTorch: {torch.__version__}; CUDA: {torch.version.cuda}")
    print(f"GPU: {torch.cuda.get_device_name()}; capability: {torch.cuda.get_device_capability()}")
    print(f"Extension: {module.__file__}")
    print(f"Entry points: {', '.join(entries)}")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tutorial_code"))
    from attention_backends import SantaPropBackend

    torch.manual_seed(1690)
    previous_pass1 = os.environ.get("SANTA_PASS1")
    try:
        for mode, block_n, valid_len in (("gqa", 32, 113), ("vec", 256, 997)):
            os.environ["SANTA_PASS1"] = mode
            for dtype in (torch.float16, torch.bfloat16):
                for batch_size in (1, 2, 6):
                    check_case(
                        module, SantaPropBackend, dtype=dtype, batch_size=batch_size,
                        mode=mode, block_n=block_n, valid_len=valid_len,
                    )
    finally:
        if previous_pass1 is None:
            os.environ.pop("SANTA_PASS1", None)
        else:
            os.environ["SANTA_PASS1"] = previous_pass1

    print("All 12 CUDA smoke cases passed. No performance benchmark was run.")


if __name__ == "__main__":
    main()
