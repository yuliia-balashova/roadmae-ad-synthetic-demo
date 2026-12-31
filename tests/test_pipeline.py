"""Functional tests of geometry, training isolation, numerical gradients and replay."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.distance import cdist

from roadmae_ad.geometry import qa_patch, sample_detrend, group512
from roadmae_ad.synthetic import make_dataset, make_qa_examples, make_perturbations, FAMILIES
from roadmae_ad import numpy_model
from roadmae_ad.scoring import fit_reference, score, save_bundle, load_bundle, robust_z
from roadmae_ad.metrics import cell_metrics


class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_dataset(groups=3, patches_per_group=18)

    def test_procedural_repeat_and_local_bounds(self):
        again = make_dataset(groups=3, patches_per_group=18)
        for key in ('points', 'features', 'tokens', 'patch_id', 'group'):
            np.testing.assert_array_equal(self.data[key], again[key])
        points = self.data['points']
        self.assertEqual(points.shape, (54, 512, 3))
        self.assertTrue(np.all(np.abs(points[:, :, :2]) <= [1., 2.]))
        self.assertEqual(len(set(self.data['patch_id'])), 54)
        self.assertTrue(all(q['qa_pass'] for q in self.data['qa']))

    def test_gate_independent_failure_modes_and_tilt_invariance(self):
        examples = make_qa_examples()
        self.assertTrue(examples['clean_surface']['qa']['qa_pass'])
        self.assertFalse(examples['insufficient_support']['qa']['eligible'])
        self.assertEqual(examples['high_mad']['qa']['reason'], 'mad')
        self.assertEqual(examples['wide_residual_range']['qa']['reason'], 'range')
        base = examples['clean_surface']['points']
        tilted = base.copy()
        tilted[:, 2] += 0.02*base[:, 0] - 0.03*base[:, 1] + 0.1
        before, after = qa_patch(base), qa_patch(tilted)
        for key in ('mad_mm', 'range_mm', 'rms_mm'):
            self.assertAlmostEqual(before[key], after[key], places=9)

    def test_injections_preserve_xy_and_discrete_peak(self):
        points, ids = self.data['points'][:4], self.data['patch_id'][:4]
        variants = make_perturbations(points, ids)
        self.assertEqual(tuple(variants), FAMILIES)
        for value in variants.values():
            np.testing.assert_array_equal(value['points'][:, :, :2], points[:, :, :2])
            peak = np.max(np.abs(value['points'][:, :, 2]-points[:, :, 2]), axis=1)
            np.testing.assert_allclose(peak, .005, atol=1e-7, rtol=0)
            self.assertEqual([r['base_patch_id'] for r in value['rows']], ids.tolist())

    def test_token_units_and_empty_cell(self):
        # A constant-height patch occupying only the first grid cell.
        patch = np.tile(np.array([-.75, -1.5, .01], np.float32), (1, 512, 1))
        token = group512(patch)[0]
        np.testing.assert_allclose(token[0], [-.75, -.75, .2, 0, .2, .2, .2, 1], atol=2e-7)
        np.testing.assert_array_equal(token[1:, 2:], np.zeros((15, 6), np.float32))

    def test_invalid_input_rejected(self):
        with self.assertRaises(ValueError):
            sample_detrend(np.zeros((511, 3)), 'SYN-TOO-SMALL')
        with self.assertRaises(ValueError):
            qa_patch(np.array([[1000., 0., 0.]]))


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_dataset(groups=3, patches_per_group=18)
        cls.train = cls.data['group'] != 'SYN-G03'
        cls.test = ~cls.train
        cls.model, cls.losses = numpy_model.fit_model(cls.data['tokens'][cls.train], epochs=2)
        cls.reference = fit_reference(cls.model, cls.data['tokens'][cls.train],
                                      cls.data['features'][cls.train])

    def test_seeded_training_is_repeatable(self):
        other, losses = numpy_model.fit_model(self.data['tokens'][self.train], epochs=2)
        np.testing.assert_array_equal(losses, self.losses)
        initial = numpy_model.RoadMAE512()
        changed = False
        for name in self.model.params:
            np.testing.assert_array_equal(other.params[name], self.model.params[name])
            changed |= not np.array_equal(initial.params[name], self.model.params[name])
        self.assertTrue(changed)
        self.assertTrue(np.isfinite(self.losses).all())

    def test_clone_initialization_and_shared_mask_behavior(self):
        model = numpy_model.RoadMAE512()
        for name in model.params:
            if name.startswith('enc.layers.0.'):
                counterpart = name.replace('enc.layers.0.', 'enc.layers.1.')
                np.testing.assert_array_equal(model.params[name], model.params[counterpart])
                self.assertFalse(np.shares_memory(model.params[name], model.params[counterpart]))
        tokens = self.data['tokens'][:2]
        mask = np.zeros((2, 16), bool)
        mask[:, [1, 4, 9]] = True
        prediction, _ = model.forward(tokens, mask)
        np.testing.assert_allclose(prediction[:, 1], prediction[:, 4], atol=1e-6)
        np.testing.assert_allclose(prediction[:, 1], prediction[:, 9], atol=1e-6)

    def test_loss_gradient_by_independent_finite_differences(self):
        model = numpy_model.RoadMAE512(dtype=np.float64)
        tokens = self.data['tokens'][:2].astype(np.float64)
        mask = numpy_model.fixed_mask(2, 16, 51)
        loss, gradients = model.loss_and_grad(tokens, mask)

        def direct_loss():
            prediction, _ = model.forward(tokens, mask)
            difference = np.abs(prediction[mask] - tokens[:, :, 2:7][mask])
            return float(np.mean(np.where(difference < .1, 5*difference**2, difference-.05)))

        self.assertAlmostEqual(loss, direct_loss(), places=12)
        step = 1e-6
        for name, value in model.params.items():
            index = np.unravel_index(np.argmax(np.abs(gradients[name])), value.shape)
            saved = float(value[index])
            value[index] = saved + step
            plus = direct_loss()
            value[index] = saved - step
            minus = direct_loss()
            value[index] = saved
            numerical = (plus-minus)/(2*step)
            self.assertAlmostEqual(numerical, float(gradients[name][index]), delta=3e-5,
                                   msg=name)

    def test_training_references_exclude_self_and_do_not_mutate(self):
        ref = self.reference
        distance = cdist(ref.train_embeddings, ref.train_embeddings)
        np.fill_diagonal(distance, np.inf)
        np.testing.assert_allclose(ref.latent_reference, distance.min(axis=1), rtol=2e-5, atol=2e-6)
        np.testing.assert_array_equal(ref.train_features, self.data['features'][self.train])
        before = {name: getattr(ref, name).copy() for name in
                  ('train_features', 'train_embeddings', 'reconstruction_reference',
                   'latent_reference', 'local_reference')}
        values, parts = score(self.model, ref, self.data['tokens'][self.test],
                              self.data['features'][self.test])
        np.testing.assert_allclose(values, sum(parts.values())/3, rtol=1e-6)
        for name, value in before.items():
            np.testing.assert_array_equal(getattr(ref, name), value)

    def test_saved_bundle_replays_scores_and_refuses_overwrite(self):
        tokens, features = self.data['tokens'][self.test], self.data['features'][self.test]
        expected, _ = score(self.model, self.reference, tokens, features)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)/'bundle'
            save_bundle(directory, self.model, self.reference, metadata={'test': True})
            restored, reference, metadata = load_bundle(directory)
            actual, _ = score(restored, reference, tokens, features)
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(metadata, {'test': True})
            with self.assertRaises(FileExistsError):
                save_bundle(directory, self.model, self.reference)

    def test_reference_standardization(self):
        expected = (np.array([0., 2., 4.])-2)/(2+1e-8)
        np.testing.assert_array_equal(robust_z(np.array([0., 2., 4.]), np.arange(5.)), expected)


class MetricTests(unittest.TestCase):
    def test_perfect_and_tied_metrics_and_pair_integrity(self):
        rows = [dict(window_id=f'{base}:{label}', base_patch_id=str(base), held_out_group='G',
                     family='A1', method='test', amplitude_mm=5., label=label,
                     condition='clean' if label == 0 else 'perturbed', score=float(label))
                for base in range(3) for label in (0, 1)]
        perfect = cell_metrics(rows)[0]
        self.assertEqual((perfect['AUROC'], perfect['AP'], perfect['paired_wins']), (1., 1., 3))
        tied = copy.deepcopy(rows)
        for row in tied:
            row['score'] = 1.
        result = cell_metrics(tied)[0]
        self.assertEqual((result['AUROC'], result['AP'], result['paired_ties']), (.5, .5, 3))
        with self.assertRaises(ValueError):
            cell_metrics(rows[:-1])


@unittest.skipUnless(importlib.util.find_spec('torch') is not None, 'PyTorch is not installed')
class TorchParityTests(unittest.TestCase):
    def test_identical_weights_forward_loss_and_gradients(self):
        import torch
        from roadmae_ad.model import RoadMAE512
        torch.set_num_threads(1)
        tokens = make_dataset(groups=2, patches_per_group=2)['tokens'][:2].astype(np.float64)
        mask = numpy_model.fixed_mask(2, 16, 73)
        numpy = numpy_model.RoadMAE512(dtype=np.float64)
        reference = RoadMAE512().double()
        reference.load_state_dict({k:torch.from_numpy(v.copy()) for k,v in numpy.params.items()})
        reference.train()
        x, m = torch.from_numpy(tokens), torch.from_numpy(mask)
        prediction, embedding = reference(x, m)
        expected_pred, expected_emb = numpy.forward(tokens, mask)
        np.testing.assert_allclose(prediction.detach().numpy(), expected_pred, rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(embedding.detach().numpy(), expected_emb, rtol=1e-7, atol=1e-8)
        loss = torch.nn.functional.smooth_l1_loss(prediction[m], x[:, :, 2:7][m], beta=.1)
        loss.backward()
        expected_loss, gradients = numpy.loss_and_grad(tokens, mask)
        self.assertAlmostEqual(float(loss.detach()), expected_loss, places=10)
        for name, parameter in reference.named_parameters():
            np.testing.assert_allclose(parameter.grad.numpy(), gradients[name], rtol=1e-5, atol=1e-7,
                                       err_msg=name)


if __name__ == '__main__':
    unittest.main()
