"""Audit the published dataset and model without contacting data providers."""
import csv
import json
import unittest
from collections import Counter
from pathlib import Path

DATA = Path(__file__).parent / "docs" / "analiz_veri_seti.csv"
TARGETS = {"result": "y", "over25": "y_over25", "btts": "y_btts",
           "home_goal": "y_home_goal", "away_goal": "y_away_goal"}


class DatasetAudit(unittest.TestCase):
    def test_targets_and_dates(self):
        previous = ""
        fixtures = set()
        with DATA.open(encoding="utf-8-sig", newline="") as stream:
            for r in csv.DictReader(stream):
                fixture = r["season"], r["home_team"], r["away_team"]
                self.assertNotIn(fixture, fixtures)
                fixtures.add(fixture)
                self.assertGreaterEqual(r["kickoff"], previous)
                previous = r["kickoff"]
                h, a = float(r["hg"]), float(r["ag"])
                expected = [2 if h > a else int(h == a), h+a > 2,
                            h > 0 and a > 0, h > 0, a > 0]
                self.assertEqual([int(r[k]) for k in TARGETS.values()], expected)
        self.assertTrue(fixtures)


class ModelAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import pandas as pd
        cls.data = pd.read_csv(DATA, parse_dates=["kickoff"])
        cls.features = [c for c in cls.data if c.startswith(("H_", "A_", "Fark_", "Elo_"))]

    def test_reject_leakage(self):
        from lab_model import train
        for field in ["hg", "ag", *TARGETS.values()]:
            with self.assertRaises(ValueError):
                train(self.data, self.features + [field])
        with self.assertRaises(ValueError):
            train(self.data, self.features, self.data.season.iloc[0])

    def test_forecast_and_audit(self):
        from lab_model import train
        predict, metrics = train(self.data, self.features)
        json.dumps(metrics, allow_nan=False)
        rows = self.data[self.features].tail(3)
        self.assertEqual(predict(rows.iloc[:0]), [])
        forecasts = predict(rows)
        self.assertEqual(len(forecasts), len(rows))
        for forecast in forecasts:
            self.assertEqual(set(forecast), set(TARGETS))
            for key, probs in forecast.items():
                self.assertEqual(len(probs), 3 if key == "result" else 2)
                self.assertTrue(all(0 <= p <= 1 for p in probs))
                self.assertAlmostEqual(sum(probs), 1)
        mask = self.data.season == self.data.season.iloc[-1]
        for key, target in TARGETS.items():
            report = metrics[key]
            counts = Counter(self.data.loc[~mask, target])
            majority = max(sorted(counts), key=counts.get)
            actual = self.data.loc[mask, target]
            self.assertAlmostEqual(report["baseline"], (actual == majority).mean())
            matrix = report["confusion_matrix"]
            self.assertEqual([sum(row) for row in matrix],
                             [(actual == i).sum() for i in range(len(matrix))])
            self.assertEqual(report["collapsed"], sum(sum(c) > 0 for c in zip(*matrix)) == 1)
            self.assertAlmostEqual(report["accuracy"],
                                   sum(row[i] for i, row in enumerate(matrix)) / len(actual))
            for candidate in report["walk_forward"]:
                for fold in candidate["folds"]:
                    end = fold["training_and_calibration_rows"] + fold["validation_rows"]
                    self.assertLessEqual(end, len(self.data) - len(actual))


if __name__ == "__main__":
    unittest.main()
