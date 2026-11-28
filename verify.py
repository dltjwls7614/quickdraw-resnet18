"""Meaningful checks for prefix semantics, future leakage and stop accounting.

Always runs NumPy/Pillow and real policy-function logic checks. If torch and
torchvision are installed, also checks the actual ResNet forward/backward,
parameter count and operation counter on CPU. Does not need QuickDraw data.
"""
import ast
import importlib.util
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from data import CLASSES, prefix_count, render_prefix, SketchStore


class PrefixTests(unittest.TestCase):
    def test_ceil_without_floating_artifact(self):
        for n in range(1, 201):
            counts = [prefix_count(n, step) for step in range(1, 11)]
            self.assertEqual(counts[-1], n)
            self.assertEqual(counts, sorted(counts))
            for step, count in enumerate(counts, 1):
                self.assertGreaterEqual(count * 10, n * step)
                self.assertLess((count - 1) * 10, n * step)

    def test_no_future_geometry_leakage(self):
        a = np.array([[0, 0, 0], [20, 0, 0], [0, 10, 1], [30, 20, 0]])
        b = a.copy()
        b[3] = [-10000, 10000, 1]
        np.testing.assert_array_equal(render_prefix(a, 3), render_prefix(b, 3))
        np.testing.assert_array_equal(render_prefix(a, 3), render_prefix(a[:3], 3))

    def test_no_line_across_pen_lift(self):
        seq = np.array([[0, 0, 0], [20, 0, 1], [0, 20, 0], [20, 0, 1]])
        image = render_prefix(seq, 4)
        self.assertEqual(int(image[64, 64]), 0)
        self.assertGreater(int(image[:50].max()), 0)
        self.assertGreater(int(image[-50:].max()), 0)

    def test_pen_state_applies_to_next_movement(self):
        # The second point ends a stroke; the third is a move to a new stroke.
        # Incorrectly using the *current* flag would draw the right segment only.
        seq = np.array([[0, 0, 0], [10, 0, 1], [10, 0, 0]])
        image = render_prefix(seq, 3)
        self.assertGreater(int(image[64, 36]), 100)
        self.assertEqual(int(image[64, 92]), 0)

    def test_one_point_is_visible_and_finite(self):
        image = render_prefix(np.array([[7, -19, 1]]), 1)
        self.assertEqual(image.shape, (128, 128))
        self.assertEqual(image.dtype, np.uint8)
        self.assertGreater(int(image.max()), 0)
        self.assertTrue(np.isfinite(image).all())

    def test_duplicate_prefix_is_identical(self):
        s = np.array([[0, 0, 0], [10, 10, 1]])
        np.testing.assert_array_equal(render_prefix(s, prefix_count(2, 1)),
                                      render_prefix(s, prefix_count(2, 2)))

    def test_empty_prefix_rejected(self):
        with self.assertRaises(ValueError):
            render_prefix(np.zeros((3, 3)), 0)

    def test_packed_store_preserves_labels_and_boundaries(self):
        # Temporarily override expected counts for synthetic files only.
        import json
        import data
        old = data.COUNTS.copy()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                data.COUNTS['test'] = 2
                root = Path(tmp)
                (root / 'manifest.json').write_text(json.dumps({'classes': CLASSES}))
                for label, name in enumerate(CLASSES):
                    base = root / 'packed' / 'test' / name
                    base.mkdir(parents=True)
                    np.save(base / 'points.npy', np.array([[label, 0, 0], [1, 0, 1], [7, 7, 1]], dtype=np.int16))
                    np.save(base / 'offsets.npy', np.array([0, 2, 3]))
                store = SketchStore(root, 'test')
                self.assertEqual(len(store), 40)
                self.assertEqual(store[2][1], 1)
                self.assertEqual(len(store[1][0]), 1)
                self.assertEqual(store[38][1], 19)
                self.assertEqual(store.mean_length, 1.5)
                with self.assertRaises(IndexError):
                    store[40]
            finally:
                data.COUNTS.update(old)


def load_policy(predictions, function_name='policy_pass'):
    # Load the actual policy function directly from its AST, removing only its
    # inference-mode decorator. This avoids faking a torch installation.
    tree = ast.parse(Path(__file__).with_name('run.py').read_text())
    function = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == function_name)
    function.decorator_list = []
    code = compile(ast.Module(body=[function], type_ignores=[]), 'run.py', 'exec')
    sequence = iter(predictions)
    calls = []

    def predict(_, image):
        calls.append(image)
        return next(sequence)

    namespace = {'time': time, 'prefix_count': prefix_count, 'predict': predict,
                 'tqdm': lambda iterable, **kwargs: iterable,
                 'tensor_image': lambda seq, count, size, device: count,
                 'synchronize': lambda device: None}
    exec(code, namespace)
    return namespace[function_name], calls


class StoppingTests(unittest.TestCase):
    def run_policy(self, n, predictions):
        policy, calls = load_policy(predictions)
        result = policy(None, np.zeros((n, 3)), 128, None, .90)
        return result, calls

    def test_threshold_is_inclusive_and_exits_immediately(self):
        result, calls = self.run_policy(100, [(.89, 1), (.90, 2)])
        self.assertEqual(result['stop_step'], 2)
        self.assertEqual(result['predicted'], 2)
        self.assertEqual(calls, [10, 20])
        self.assertEqual(result['nominal_fraction'], .2)

    def test_fallback_at_last_observation(self):
        result, calls = self.run_policy(100, [(.89, i) for i in range(10)])
        self.assertEqual(result['stop_step'], 10)
        self.assertEqual(result['predicted'], 9)
        self.assertEqual(result['forward_calls'], 10)
        self.assertFalse(result['threshold_reached'])
        self.assertEqual(len(calls), 10)

    def test_repeated_prefixes_do_not_cost_extra_calls(self):
        result, calls = self.run_policy(2, [(.7, 3), (.7, 4)])
        self.assertEqual(calls, [1, 2])
        self.assertEqual(result['stop_step'], 10)
        self.assertEqual(result['forward_calls'], 2)

    def test_nominal_fraction_differs_from_actual_rounded_fraction(self):
        result, calls = self.run_policy(8, [(.99, 0)])
        self.assertEqual(calls, [1])
        self.assertEqual(result['nominal_fraction'], .1)
        self.assertEqual(result['actual_point_fraction'], .125)

    def test_full_reference_always_uses_one_complete_input(self):
        reference, calls = load_policy([(.99, 0), (.99, 0)], 'full_sketch_reference')
        class DummyModel:
            def eval(self):
                return self
        store = [(np.zeros((8, 3)), 0), (np.zeros((50, 3)), 1)]
        result = reference(DummyModel(), store, 128, None, 592193536)
        self.assertEqual(calls, [8, 50])
        self.assertEqual(result['accuracy_percent'], 50.)
        self.assertEqual(result['flops_MAC1_per_sketch'], 592193536)
        self.assertEqual(result['forward_calls_per_sketch'], 1)


HAS_TORCH = importlib.util.find_spec('torch') is not None and importlib.util.find_spec('torchvision') is not None


@unittest.skipUnless(HAS_TORCH, 'PyTorch/torchvision not installed in this environment')
class ModelTests(unittest.TestCase):
    def test_actual_model_forward_backward_and_macs(self):
        import torch
        from run import build_model, forward_macs
        torch.set_num_threads(2)
        model = build_model()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 11186772)
        model.train()
        prediction = model(torch.randn(2, 3, 128, 128))
        self.assertEqual(tuple(prediction.shape), (2, 20))
        loss = torch.nn.functional.cross_entropy(prediction, torch.tensor([0, 19]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(model.conv1.weight.grad).all())
        model.eval()
        count = forward_macs(model, 128, torch.device('cpu'))
        self.assertEqual(count, 592193536)


if __name__ == '__main__':
    unittest.main(verbosity=2)
