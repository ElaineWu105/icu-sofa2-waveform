"""CPU tests for the L1 compressor. Run with `bash run.sh test` (needs `source env.sh` for the shared imports)."""
import unittest

import numpy as np
import torch

from model_l1c import D, FLOOR, K, MOD, PATCH, PRED_FLOOR, WIN, L1Compressor, block_mask, sigreg
from probes import metrics
from quality import charlton, orphanidou, ppg_beats
from weights import errors


class Masking(unittest.TestCase):
    def test_nine_windows_in_one_or_two_spans_of_at_least_three(self):
        rng = np.random.default_rng(0)
        for _ in range(2000):
            visible = block_mask(rng)
            self.assertEqual(int((~visible).sum()), 9)
            edges = np.flatnonzero(np.diff(np.concatenate(([1], visible.astype(int), [1]))))
            spans = edges[1::2] - edges[::2]
            self.assertIn(len(spans), (1, 2))
            self.assertTrue((spans >= 3).all())


class Model(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.randn(2, WIN, MOD, PATCH, D)
        self.x1 = torch.randn(2, WIN, MOD, PATCH, D)
        self.visible = torch.from_numpy(np.stack([block_mask(np.random.default_rng(i)) for i in range(2)]))
        self.w = torch.tensor([[0.0, 0.3, 0.9], [0.05, 0.6, 0.2]])

    def test_shapes_and_weights_with_the_ema_teacher(self):
        model = L1Compressor(target="ema")
        out = model(self.x, self.x1, self.visible, self.w, step=0)
        self.assertEqual(tuple(model.encoder(self.x).shape), (2, MOD * K, D))
        self.assertEqual(tuple(model.decoder(model.encoder(self.x)).shape), (2, WIN, MOD, PATCH, D))
        expected = (torch.clamp(1 - self.w, min=FLOOR) * out["l_ae"] + torch.clamp(self.w, min=PRED_FLOOR) * out["l_jepa"]).sum(1).mean()
        self.assertTrue(torch.allclose(out["loss"], expected, atol=1e-5))

    def test_teacher_gets_no_gradient_and_follows_the_student(self):
        model = L1Compressor(target="ema")
        self.assertFalse(any(p.requires_grad for p in model.teacher.parameters()))
        model(self.x, self.x1, self.visible, self.w, step=0)["loss"].backward()
        self.assertTrue(all(p.grad is None for p in model.teacher.parameters()))
        with torch.no_grad():
            for p in model.encoder.parameters():
                p.add_(1.0)
        model.update_teacher(0.0)
        for t, s in zip(model.teacher.parameters(), model.encoder.parameters()):
            self.assertTrue(torch.equal(t, s))

    def test_teacher_target_is_layer_normalized(self):
        z = L1Compressor(target="ema").teacher_z(self.x1)
        self.assertTrue(torch.allclose(z.mean(-1), torch.zeros(2, MOD * K), atol=1e-4))

    def test_masked_windows_do_not_change_the_masked_view(self):
        model = L1Compressor(target="ema").eval()
        changed = self.x.clone()
        changed[~self.visible] += 5.0
        with torch.no_grad():
            self.assertTrue(torch.allclose(model.encoder(self.x, self.visible), model.encoder(changed, self.visible), atol=1e-4))

    def test_shared_target_keeps_sigreg_in_the_loss(self):
        out = L1Compressor(target="shared")(self.x, self.x1, self.visible, self.w, step=0)
        self.assertGreater(float(out["sigreg"]), 0.0)


class SIGReg(unittest.TestCase):
    def test_gaussian_scores_lower_than_a_collapsed_set(self):
        torch.manual_seed(0)
        gaussian = torch.randn(4, 256, 64)
        collapsed = torch.ones(4, 256, 64) + 0.01 * torch.randn(4, 256, 64)
        self.assertLess(float(sigreg(gaussian, step=1)), float(sigreg(collapsed, step=1)) / 10)


class FastSlowWeight(unittest.TestCase):
    def test_gain_is_one_when_the_last_minute_equals_the_next_clip_and_zero_when_stationary(self):
        rng = np.random.default_rng(0)
        drift = np.concatenate((np.zeros((12, 8)), np.ones((24, 8)) * 3.0))[None] + 0.01 * rng.standard_normal((1, 36, 8))
        noise = rng.standard_normal((1, 36, 8))
        good = np.ones((1, 36), bool)
        for h, low, high in ((drift, .99, 1.0), (noise, 0.0, 0.3)):
            e_mean, e_copy = errors(h.astype(np.float32), good, "cpu")
            w = max(0.0, 1 - e_copy[0] / e_mean[0])
            self.assertTrue(low <= w <= high, w)

    def test_bad_windows_do_not_enter_the_statistic(self):
        rng = np.random.default_rng(1)
        h = rng.standard_normal((1, 36, 8)).astype(np.float32)
        good = np.ones((1, 36), bool)
        good[0, :6] = False
        spoiled = h.copy()
        spoiled[0, :6] += 50.0          # artifact in the first minute of clip t, flagged as bad
        for a, b in zip(errors(h, good, "cpu"), errors(spoiled, good, "cpu")):
            self.assertTrue(np.allclose(a, b))


class SignalQuality(unittest.TestCase):
    fs = 250

    def pulse(self, rate=75, noise=0.0, seconds=10, seed=0):
        t = np.arange(seconds * self.fs) / self.fs
        x = np.zeros_like(t)
        for beat in np.arange(0.3, seconds, 60 / rate):
            x += np.exp(-((t - beat) / 0.08) ** 2)
        return x + noise * np.random.default_rng(seed).standard_normal(len(t))

    def test_clean_ppg_passes_and_noise_fails(self):
        clean = self.pulse()
        self.assertTrue(orphanidou(clean, ppg_beats(clean), .86))
        noise = np.random.default_rng(0).standard_normal(2500)
        self.assertFalse(orphanidou(noise, ppg_beats(noise), .86))

    def test_heart_rate_outside_40_to_180_fails(self):
        slow = self.pulse(rate=30)
        self.assertFalse(orphanidou(slow, ppg_beats(slow), .86))

    def test_clean_breathing_passes_and_flat_noise_fails(self):
        t = np.arange(30 * self.fs) / self.fs
        breath = np.sin(2 * np.pi * 0.25 * t)
        self.assertTrue(charlton(breath))
        self.assertFalse(charlton(np.random.default_rng(0).standard_normal(len(t))))


class ProbeMetrics(unittest.TestCase):
    def test_within_patient_r2_ignores_patient_offsets(self):
        rng = np.random.default_rng(0)
        g = np.repeat(np.arange(20), 30)
        offset = rng.normal(0, 10, 20)[g]
        inside = rng.normal(0, 1, len(g))
        y = offset + inside
        only_offsets = offset + 0.0
        m = metrics(y, only_offsets, g)
        self.assertGreater(m["r2"], 0.9)
        self.assertLess(abs(m["within_r2"]), 0.05)
        self.assertAlmostEqual(metrics(y, y, g)["within_r2"], 1.0)


if __name__ == "__main__":
    unittest.main()
