import unittest
from collections import Counter
import pandas as pd
from lab_model import train
from selection import select, legacy, previous
from archive import choices

class Ranking(unittest.TestCase):
    def test_replay(self):
        data = pd.read_csv("docs/analiz_veri_seti.csv", parse_dates=["kickoff"])
        features = [c for c in data if c.startswith(("H_", "A_", "Fark_", "Elo_"))]
        past = data[data.season < "2025-26"]
        test = data[data.season == "2025-26"]
        self.assertLess(past.kickoff.max(),test.kickoff.min())
        predict, audit = train(past,features,"2024-25")
        predictions = predict(test[features])
        for rule in (legacy,previous,select):
            counts = Counter()
            hits = baseline = 0
            for row, p in zip(test.itertuples(),predictions,strict=True):
                k, level = rule(p,audit,[],.5)
                self.assertEqual(level,"Düşük")
                if rule is select and k is None:
                    counts["skipped"]+=1
                    continue
                if rule is select:
                    self.assertIn(k, ("result","over25","btts"))
                counts[k]+=1
                y = row.y if k=="result" else getattr(row,"y_"+k)
                hits += int(choices(dict(probs=p,main=k))[k]==y)
                baseline += int(audit[k]["majority_class"]==y)
            print("REPLAY",rule.__name__,hits,baseline,dict(counts))
            self.assertEqual(sum(counts.values()),len(test))
