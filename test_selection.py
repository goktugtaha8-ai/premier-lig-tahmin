import unittest
from selection import select
from panel import match_card, MARKETS


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.p = {k: [.05,.95] for k in MARKETS}
        self.p["result"] = [.22,.26,.52]
        self.m = {k: dict(accuracy=.75, baseline=.75, collapsed=True, test_rows=100) for k in MARKETS}

    def test_reject_constant_heads(self):
        self.m["result"].update(accuracy=.49, baseline=.43, collapsed=False)
        self.assertEqual(select(self.p, self.m, [], .4), ("result","Düşük"))

    def test_no_supported_category(self):
        self.assertEqual(select(self.p, self.m, [], 1)[1], "Düşük")

    def test_single_main_and_local_date(self):
        html = match_card(dict(home="<A>", away="B", main="result", confidence="Düşük",
                               probs=self.p, kickoff="2026-12-01T22:30:00Z"))
        self.assertEqual(html.count("ANA TAHMİN"), 1)
        self.assertIn("02.12.2026 · 01:30", html)
        self.assertNotIn("<A>", html)
        for name in MARKETS.values():
            self.assertIn(name, html)

    def test_team_goals_never_primary(self):
        for k in ("home_goal", "away_goal"):
            self.m[k].update(accuracy=.99, baseline=.5, collapsed=False)
            self.p[k] = [0,1]
        self.assertIn(select(self.p,self.m,[],1)[0], ("result","over25","btts"))
