"""Independent Shapley axioms and intervention checks. OpenAI Codex assisted."""
from importlib.util import module_from_spec, spec_from_file_location
from itertools import permutations
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

spec = spec_from_file_location('shap21', Path(__file__).resolve().parents[1]/'scripts/shap21.py')
shap = module_from_spec(spec)
spec.loader.exec_module(shap)


class GroupedInterventions(unittest.TestCase):
    def test_efficiency_additivity_and_independent_order_average(self):
        rng = np.random.default_rng(271021)
        a, b = rng.normal(size=(2, 64, 2, 2, 2))
        phi = shap.explain(a)
        np.testing.assert_allclose(phi.sum(axis=0), a[-1]-a[0], atol=1e-12)
        np.testing.assert_allclose(shap.explain(2*a-b), 2*phi-shap.explain(b), atol=1e-12)
        # All 720 feature orders, independent of coalition-size weights.
        by_order = np.zeros_like(phi)
        for order in permutations(range(6)):
            previous = 0
            for j in order:
                following = previous | (1 << j)
                by_order[j] += a[following]-a[previous]
                previous = following
        np.testing.assert_allclose(phi, by_order/720, atol=1e-12)

    def test_symmetry_and_dummy(self):
        # A three-way interaction shares its surplus equally. Feature 4 has
        # an additive negative effect. Features 1 and 3 do nothing.
        games = np.array([5.+9.*((k & 37) == 37)-2.*bool(k & 16) for k in range(64)])
        np.testing.assert_allclose(shap.explain(games), [3.,0.,3.,0.,-2.,3.], atol=1e-12)
        np.testing.assert_array_equal(shap.explain(np.ones(64)), np.zeros(6))
        with self.assertRaises(ValueError):
            shap.explain(games[:-1])
        games[8] = np.nan
        with self.assertRaises(ValueError):
            shap.explain(games)

    def test_validation_targets_and_training_background(self):
        x, bg, ids, draw = shap.sample()
        registered = shap.design()
        self.assertEqual(x.shape, (600, 10))
        self.assertEqual(bg.shape, (32, 10))
        np.testing.assert_array_equal(x, registered['validation']['X'][ids])
        np.testing.assert_array_equal(bg, registered['train']['X'][draw])
        groups = registered['validation']['group'][ids]
        donors = registered['train']['group'][draw]
        self.assertEqual(len(set(groups)), 600)
        self.assertEqual(len(set(donors)), 32)
        self.assertTrue(set(groups).isdisjoint(donors))
        self.assertEqual(sorted(j for cols in shap.COLS for j in cols), list(range(1, 10)))
        self.assertTrue((x[:, 0] == 2500.).all() and (bg[:, 0] == 2500.).all())

    def test_conditioning_intervenes_on_whole_groups_and_preserves_donor_rows(self):
        # Four distinct donors, two per half. An interaction between rate and
        # variance detects accidental independent resampling of absent groups.
        x = np.array([2500., 2550., .25, .01, .02, .06, 2., .08, .3, -.6])
        bg = np.array([[2500., 2300.+50*i, .1+.01*i, .02+.01*i, -.01*i,
                        .04+.01*i, 1.+i, .03+i/100, .4+.1*i, -.2-i/10]
                       for i in range(4)])
        def predict(rows, side):
            gap = (rows[:, 1]/2500+rows[:, 2]+rows[:, 3]*rows[:, 5]+
                   rows[:, 4]+rows[:, 6]*rows[:, 7]+rows[:, 8]-rows[:, 9])
            price = 80.+gap
            delta = .5+.01*gap
            if side == 'P':
                discount = np.exp(-rows[:, 4]*rows[:, 2])
                price += rows[:, 1]*np.exp(-rows[:, 3]*rows[:, 2])-rows[:, 0]*discount
                delta -= discount
            return price, delta
        with patch.object(shap, 'compiler', return_value=None), \
             patch.object(shap, 'adaptive', return_value=dict(price=80., delta=.5, warnings=[])), \
             patch.object(shap, 'legal', return_value=True), \
             patch.object(shap, 'model', return_value=(predict,)):
            values, retries = shap.coalition(x, bg)
        self.assertEqual(retries, 0)
        self.assertEqual(values.shape, (64, 2, 2, 2))
        for mask in range(64):
            rows = bg.copy()
            for bit, columns in enumerate(((1,), (2,), (3,4), (5,), (6,7), (8,9))):
                if mask & (1 << bit):
                    rows[:, columns] = x[list(columns)]
            gap = predict(rows, 'C')[0]-80.
            expected = gap.reshape(2, 2).mean(axis=1)
            for side in range(2):
                np.testing.assert_allclose(values[mask, :, side, 0], expected, atol=1e-10)
                np.testing.assert_allclose(values[mask, :, side, 1], .01*expected, atol=1e-12)
        np.testing.assert_allclose(values[-1, 0], values[-1, 1], atol=1e-12)
        self.assertFalse(np.allclose(values[0, 0], values[0, 1]))
