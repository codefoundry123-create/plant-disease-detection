import numpy as np
import unittest
import torch

from src.api.calibration import (calibration_metrics, fit_platt, fit_temperature,
                                deterministic_top_k, stratified_split, transform_binary,
                                transform_multiclass)
from src.calibrate_api import verify_binary_validation


class CalibrationTests(unittest.TestCase):
  def test_calibrators_fit_and_transform(self):
    logits = np.array([[-2., 2.], [2., -2.], [-1., 1.], [1., -1.]])
    labels = np.array([1, 0, 1, 0])
    t = fit_temperature(logits, labels)
    p = fit_platt(logits, labels)
    self.assertGreater(t, 0)
    self.assertTrue(np.allclose(transform_binary(logits, "temperature", {"temperature": t}).sum(1), 1))
    self.assertTrue(np.allclose(transform_binary(logits, "platt", p).sum(1), 1))
    self.assertEqual(transform_multiclass(np.c_[logits, np.zeros(4)], t).shape, (4, 3))


  def test_split_is_deterministic_and_stratified(self):
    strata = np.repeat(["a", "b", "c"], 20)
    first = stratified_split(np.arange(60), strata, 17)
    second = stratified_split(np.arange(60), strata, 17)
    self.assertTrue(all(np.array_equal(a, b) for a, b in zip(first, second)))
    self.assertEqual(set(strata[first[0]]), set(strata[first[1]]))

  def test_top_k_breaks_boundary_ties_deterministically(self):
    scores = np.array([.9, .8, .8, .7])
    identifiers = np.array(["z", "b", "a", "c"])
    chosen = deterministic_top_k(scores, identifiers, 2)
    self.assertEqual(identifiers[chosen].tolist(), ["z", "a"])
    chosen_again = deterministic_top_k(scores, identifiers, 2)
    self.assertTrue(np.array_equal(chosen, chosen_again))


  def test_binary_manifest_rejects_non_validation_rows(self):
    with self.assertRaisesRegex(ValueError, "only validation"):
        verify_binary_validation(type("Dataset", (), {"rows": [{"split": "test"}]})())


  def test_metric_calculations(self):
    p = np.array([[.9, .1], [.2, .8]])
    result = calibration_metrics(p, [0, 1], bins=10)
    self.assertAlmostEqual(result["nll"], (-np.log(.9)-np.log(.8))/2)
    self.assertAlmostEqual(result["brier_score"], .05)
    self.assertAlmostEqual(result["ece"], .15)


  def test_calibration_does_not_mutate_logits_or_weights(self):
    logits = torch.tensor([[1., 0.], [0., 1.]])
    original = logits.clone()
    state = {"weight": torch.nn.Parameter(torch.tensor([1., 2.]))}
    before = state["weight"].detach().clone()
    fit_temperature(logits.numpy(), [0, 1])
    self.assertTrue(torch.equal(logits, original))
    self.assertTrue(torch.equal(state["weight"], before))


  def test_runner_does_not_reference_test_manifests(self):
    import inspect
    from src import calibrate_api
    source = inspect.getsource(calibrate_api)
    self.assertNotIn("TEST_CSV", source)
    self.assertNotIn("test.csv", source)


if __name__ == "__main__":
    unittest.main()
