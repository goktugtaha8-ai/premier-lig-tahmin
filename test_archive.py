from datetime import datetime, timezone, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from archive import update, key


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "archive.json"
        self.now = datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.card = dict(season="test", home="H", away="A", gw=1,
                         kickoff="2026-01-02T12:00:00Z", main="btts",
                         probs=dict(result=[.1,.2,.7], over25=[.3,.7],
                                    btts=[.1,.9], home_goal=[.2,.8], away_goal=[.8,.2]))

    def test_freeze_and_reconcile(self):
        first = update(self.path, [self.card], {}, now=self.now)
        changed = dict(self.card, main="result", gw=3)
        self.assertEqual(update(self.path, [changed], {}, now=self.now), first)
        later = self.now + timedelta(days=2)
        for k, score in [(("other","H","A"), (3,0)), (key(self.card), (None,1))]:
            self.assertEqual(update(self.path, [], {k: score}, now=later), first)
        done = update(self.path, [], {key(self.card): (2,1)}, now=later)
        self.assertEqual(done[0]["scores"], dict(result=True, over25=True, btts=True,
                                                 home_goal=True, away_goal=False))
        self.assertEqual(update(self.path, [], {key(self.card): (0,0)}, now=later), done)

    def test_no_backfill(self):
        self.assertEqual(update(self.path, [self.card], {}, now=self.now + timedelta(days=2)), [])
        self.assertEqual(update(self.path, [self.card], {key(self.card):(1,0)}, now=self.now), [])

    def test_invalid_does_not_overwrite_archive(self):
        update(self.path, [self.card], {}, now=self.now)
        before = self.path.read_bytes()
        with self.assertRaises(ValueError):
            update(self.path, [dict(self.card, away="B", probs={})], {}, now=self.now)
        self.assertEqual(self.path.read_bytes(), before)
