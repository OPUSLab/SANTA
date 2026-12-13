"""CPU-only regression tests for SANTA native-entry-point dispatch.

Run from the repository root with PyTorch installed:
    python3 -B -m unittest discover -s tests -p 'test_santa_prop_dispatch.py' -v

The native modules are stand-ins: these tests verify the Python adapter, not
CUDA kernel correctness or performance.
"""

import sys
import unittest
import warnings
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tutorial_code"))
from attention_backends import BackendError, SantaFlashBackend, SantaPropBackend


class SantaDispatchTests(unittest.TestCase):
    @staticmethod
    def inputs(batch_size=2):
        # Distinct batch rows and noncontiguous views expose accidental reuse
        # of the first sequence and missing .contiguous() calls.
        q = torch.arange(batch_size * 4 * 32).reshape(batch_size, 4, 32)[..., ::2]
        storage = torch.arange(batch_size * 5 * 32).reshape(batch_size, 5, 1, 32)
        k = storage[..., ::2]
        v = (storage + 100)[..., ::2]
        return q, k, v

    def test_scalar_dispatch_has_no_rejected_batch_call_or_valid_len(self):
        for batch_size in (1, 2):
            with self.subTest(batch_size=batch_size):
                q, k, v = self.inputs(batch_size)
                module = ModuleType("santa_prop_batch_cuda")

                def scalar(q_h, k_g, v_g, S, seed=42, block_n=0, want_vrows=False):
                    self.assertEqual(tuple(q_h.shape), (4, 16))
                    self.assertEqual(tuple(k_g.shape), (3, 1, 16))
                    self.assertEqual(k_g.shape, v_g.shape)
                    self.assertTrue(all(t.is_contiguous() for t in (q_h, k_g, v_g)))
                    self.assertEqual((S, seed, block_n, want_vrows), (8, 19, 32, False))
                    return q_h + k_g[-1] + v_g[-1], None, None

                module.decode_systematic_scalar = Mock(wraps=scalar)
                with patch.dict(sys.modules, {module.__name__: module}):
                    with warnings.catch_warnings(record=True) as seen:
                        warnings.simplefilter("always")
                        backend = SantaPropBackend(S=8, seed=19, block_n=32)
                        self.assertEqual(len(seen), 1)
                        self.assertIs(seen[0].category, RuntimeWarning)
                        self.assertIn("once per sequence", str(seen[0].message))
                        # A second decode must not reissue the construction warning.
                        for _ in range(2):
                            out = backend.decode(q, k, v, valid_len=3)
                            self.assertTrue(torch.equal(out, q + k[:, 2] + v[:, 2]))
                            self.assertTrue(out.is_contiguous())
                        self.assertEqual(len(seen), 1)

                calls = module.decode_systematic_scalar.call_args_list
                self.assertEqual(len(calls), 2 * batch_size)
                self.assertTrue(all("valid_len" not in call.kwargs for call in calls))
                self.assertFalse(backend.info()["supports_true_batch_decode"])
                self.assertEqual(backend.info()["actual_mode"], "single_loop_fallback")

    def test_batched_dispatch_preserves_cache_and_valid_len_for_prop_and_flash(self):
        for backend_cls, module_name in (
            (SantaPropBackend, "santa_prop_batch_cuda"),
            (SantaFlashBackend, "santa_flash_batch_cuda"),
        ):
            with self.subTest(backend=backend_cls.name):
                q, k, v = self.inputs()
                k, v = k.contiguous(), v.contiguous()
                module = ModuleType(module_name)

                def batched(q_bhd, k_cache, v_cache, S, seed=42, block_n=0,
                            want_vrows=False, valid_len=-1):
                    self.assertTrue(q_bhd.is_contiguous())
                    self.assertTrue(torch.equal(q_bhd, q))
                    self.assertIs(k_cache, k)
                    self.assertIs(v_cache, v)
                    self.assertEqual(tuple(k_cache.shape), (2, 5, 1, 16))
                    self.assertEqual((S, seed, block_n, want_vrows, valid_len),
                                     (8, 19, 32, False, 3))
                    return q_bhd + k_cache[:, valid_len - 1] + v_cache[:, valid_len - 1], None, None

                module.decode_systematic_batched = Mock(wraps=batched)
                module.decode_systematic_scalar = Mock(side_effect=AssertionError("unexpected scalar call"))
                with patch.dict(sys.modules, {module.__name__: module}):
                    with warnings.catch_warnings(record=True) as seen:
                        warnings.simplefilter("always")
                        backend = backend_cls(S=8, seed=19, block_n=32)
                        out = backend.decode(q, k, v, valid_len=3)
                        self.assertEqual(len(seen), 0)

                self.assertTrue(torch.equal(out, q + k[:, 2] + v[:, 2]))
                module.decode_systematic_batched.assert_called_once()
                module.decode_systematic_scalar.assert_not_called()
                self.assertTrue(backend.info()["supports_true_batch_decode"])
                self.assertEqual(backend.info()["actual_mode"], "batch")

    def test_batched_errors_are_not_hidden_by_scalar_fallback(self):
        q, k, v = self.inputs()
        for error in (
            RuntimeError("invalid cache shape or valid_len"),
            TypeError("unexpected valid_len argument"),
        ):
            with self.subTest(error=type(error).__name__):
                module = ModuleType("santa_prop_batch_cuda")
                module.decode_systematic_batched = Mock(side_effect=error)
                module.decode_systematic_scalar = Mock()
                with patch.dict(sys.modules, {module.__name__: module}):
                    backend = SantaPropBackend(S=8, seed=19, block_n=32)
                    with self.assertRaises(type(error)) as raised:
                        backend.decode(q, k, v, valid_len=3)
                self.assertIs(raised.exception, error)
                module.decode_systematic_batched.assert_called_once()
                module.decode_systematic_scalar.assert_not_called()

    def test_scalar_tensor_return_and_default_block_size(self):
        q, k, v = self.inputs()
        module = ModuleType("santa_prop_batch_cuda")

        def scalar(q_h, k_g, v_g, S, seed=42, want_vrows=False):
            # No block_n parameter: the adapter must omit it when unspecified.
            return q_h + k_g[-1] + v_g[-1]

        module.decode_systematic_scalar = Mock(wraps=scalar)
        with patch.dict(sys.modules, {module.__name__: module}):
            with self.assertWarns(RuntimeWarning):
                backend = SantaPropBackend(S=8, seed=19, block_n=None)
            out = backend.decode(q, k, v, valid_len=3)
        self.assertTrue(torch.equal(out, q + k[:, 2] + v[:, 2]))
        self.assertEqual(module.decode_systematic_scalar.call_count, 2)

    def test_missing_decode_entry_point_fails_at_construction(self):
        module = ModuleType("santa_prop_batch_cuda")
        with patch.dict(sys.modules, {module.__name__: module}):
            with self.assertRaisesRegex(BackendError, "does not expose a decode entry point"):
                SantaPropBackend(S=8, seed=19, block_n=None)


if __name__ == "__main__":
    unittest.main()
