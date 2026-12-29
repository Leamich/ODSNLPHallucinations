"""Fast consistency tests for the delivered ODS score files and protocols."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ods_compare import ROOT, load_external_scores, replay_scores, threshold_raw_scores
from pipeline import config, data
from pipeline.evaluation import make_splits


class ComparisonTests(unittest.TestCase):
    def test_saved_scores(self):
        df = data.load(config.DATA_FILE)
        y = df.label.to_numpy(dtype=int)
        groups = df.context_id.to_numpy()
        self.assertEqual((len(df), y.sum(), len(set(groups))), (689, 483, 538))
        results = ROOT / "results"
        external = load_external_scores(results / "external.csv", len(df))
        self.assertEqual(set(external), {"hhem", "nli", "judge", "entropy", "nll"})
        for source in ("nli", "hhem", "qwen"):
            raw = load_external_scores(results / f"{source}.csv", len(df))
            np.testing.assert_allclose(external[raw.columns], raw, atol=1e-14)
        for scheme, prefix in (("stratified", "ods"), ("group", "ods_group")):
            folds = np.full(len(y), -1)
            for fold, (train, test) in enumerate(make_splits(y, groups, config.CVConfig(scheme=scheme))):
                self.assertTrue((folds[test] == -1).all())
                if scheme == "group":
                    self.assertFalse(set(groups[train]) & set(groups[test]))
                folds[test] = fold
            self.assertTrue((folds >= 0).all())
            scores = replay_scores(results / f"{prefix}_scores.csv", y, folds)
            self.assertEqual(scores.shape, (689, 8))
            np.testing.assert_allclose(scores[external.columns], external, atol=1e-14)
            metrics = pd.read_csv(results / f"{prefix}_metrics.csv", index_col=0)
            self.assertEqual(set(metrics.index), set(scores))
            for key in scores:
                self.assertAlmostEqual(metrics.loc[key, "auroc"], roc_auc_score(y, scores[key]))
                self.assertAlmostEqual(metrics.loc[key, "ap"], average_precision_score(y, scores[key]))
            if scheme == "stratified":
                self.assertAlmostEqual(metrics.loc["midband_max", "auroc"], 0.7602564875675893)

    def test_raw_threshold_ignores_held_out_labels(self):
        scores = np.array([.1, .3, .8, .9, .4, .85])
        split = [(np.arange(4), np.arange(4, 6))]
        for held_out in ([0, 1], [1, 0]):
            labels = np.array([0, 0, 1, 1, *held_out])
            pred = threshold_raw_scores(scores, labels, split)
            np.testing.assert_array_equal(pred[4:], [0, 1])

    def test_row_validation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "risk.csv"
            for body in ("0,0.5\n0,0.4", "0,0.5\n1,inf", "0,0.5"):
                path.write_text("row_id,risk\n" + body)
                with self.assertRaises(ValueError):
                    load_external_scores(path, 2)
            path.write_text("row_id,risk\n1,0.2\n0,0.9")
            np.testing.assert_allclose(load_external_scores(path, 2).risk, [.9, .2])


if __name__ == "__main__":
    unittest.main()
