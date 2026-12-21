"""Offline weekly 1X2 benchmark. Requires requirements.txt and xgboost>=2,<4."""

import json
import os
from collections import defaultdict, deque
from pathlib import Path

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import confusion_matrix, log_loss, precision_recall_fscore_support
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEASONS = ("2022-23", "2023-24", "2024-25", "2025-26")
LABELS = [0, 1, 2]


def history():
    data = pd.read_csv("docs/analiz_veri_seti.csv",
                       usecols=["season", "home_team", "away_team", "kickoff", "hg", "ag"])
    data = data.loc[data.season.isin(SEASONS)].copy()
    data["kickoff"] = pd.to_datetime(data.kickoff, utc=True)
    if data.isna().any().any() or data.duplicated(["season", "home_team", "away_team"]).any():
        raise ValueError("Missing or duplicate historical match")
    if (data.kickoff >= pd.Timestamp("2026-07-01", tz="UTC")).any():
        raise ValueError("Out-of-window kickoff")
    data = data.sort_values("kickoff", kind="stable")
    data["week"] = data.kickoff.dt.normalize() - pd.to_timedelta(data.kickoff.dt.weekday, unit="D")
    return data


def score_probs(x, goals, future):
    # Independent Poisson scorelines. Geometric recurrence avoids factorials.
    def distribution(y):
        rate = PoissonRegressor(alpha=.5).fit(x, y).predict(future)[:, None]
        terms = np.cumprod(rate / np.arange(1, 31), axis=1)
        mass = np.column_stack([np.ones(len(rate)), terms])
        return mass / mass.sum(axis=1, keepdims=True)

    home, away = (distribution(y) for y in goals.T)
    joint = home[:, :, None] * away[:, None, :]
    return np.column_stack([np.triu(joint, 1).sum((1, 2)), np.trace(joint, axis1=1, axis2=2),
                            np.tril(joint, -1).sum((1, 2))])


def fit_week(features, scores, current):
    scaler = StandardScaler().fit(features)
    x, future = scaler.transform(features), scaler.transform(current)
    goals = np.asarray(scores)
    y = np.sign(goals[:, 0] - goals[:, 1]).astype(int) + 1
    models = {
        "mlp": MLPClassifier(hidden_layer_sizes=(12,), activation="tanh", alpha=.5,
                             random_state=42, max_iter=350, tol=.0005),
        "logistic": LogisticRegression(max_iter=300),
        "random_forest": RandomForestClassifier(n_estimators=80, min_samples_leaf=12,
                                                 random_state=42, n_jobs=1),
        "xgboost": XGBClassifier(objective="multi:softprob", n_estimators=50, max_depth=3,
                                  learning_rate=.05, tree_method="hist", random_state=42, n_jobs=1),
    }
    probs = {name: m.fit(x, y).predict_proba(future) for name, m in models.items()}
    probs["poisson"] = score_probs(x, goals, future)
    probs["ensemble"] = np.mean(list(probs.values()), axis=0)
    probs["majority"] = np.tile(np.bincount(y, minlength=3) / len(y), (len(future), 1))
    return probs


def simulate(data):
    elo = defaultdict(lambda: 1500.)
    form = defaultdict(lambda: deque(maxlen=6))
    features, scores, records = [], [], []

    def stats(key):
        # Neutral prior contributes two matches until enough team history exists.
        return ((np.sum(form[key], axis=0) + np.array([2.7, 2.7, 2.7])) / (len(form[key]) + 2)).tolist()

    for week, block in data.groupby("week", sort=True):
        games = list(block.itertuples())
        current = []
        for r in games:
            h, a = r.home_team, r.away_team
            current.append([elo[h] - elo[a]] + stats(h) + stats(a) + stats((h, "H")) + stats((a, "A")))
        if games[0].season in SEASONS[2:]:
            predictions = fit_week(features, scores, current)
            for i, r in enumerate(games):
                records.append(dict(season=r.season, monday=week.date().isoformat(),
                                    kickoff=r.kickoff.isoformat(), home=r.home_team, away=r.away_team,
                                    training_rows=len(scores), actual=int(np.sign(r.hg - r.ag)) + 1,
                                    probabilities={k: v[i].tolist() for k, v in predictions.items()}))
        # No game in this block can affect any prediction for the same week.
        features.extend(current)
        for r in games:
            scores.append([r.hg, r.ag])
            h, a = r.home_team, r.away_team
            result = .5 + .5 * np.sign(r.hg - r.ag)
            delta = 20 * (result - 1 / (1 + 10 ** ((elo[a] - elo[h] - 55) / 400)))
            elo[h] += delta
            elo[a] -= delta
            for team, venue, gf, ga in ((h, "H", r.hg, r.ag), (a, "A", r.ag, r.hg)):
                row = [gf, ga, 3 if gf > ga else int(gf == ga)]
                form[team].append(row)
                form[team, venue].append(row)
    return records


def summarize(records):
    actual = np.array([r["actual"] for r in records])
    output = {}
    for name in records[0]["probabilities"]:
        p = np.array([r["probabilities"][name] for r in records], dtype=float)
        if not np.allclose(p.sum(axis=1), 1) or (p < 0).any():
            raise ValueError(name)
        p /= p.sum(axis=1, keepdims=True)
        pred = p.argmax(axis=1)
        pr, re, f1, _ = precision_recall_fscore_support(actual, pred, labels=LABELS, average=None, zero_division=0)
        output[name] = dict(n=len(records), correct=int((actual == pred).sum()),
                            accuracy=float((actual == pred).mean()), balanced_accuracy=float(re.mean()),
                            precision=float(pr.mean()), recall=float(re.mean()), f1=float(f1.mean()),
                            draw_recall=float(re[1]), collapsed=bool(np.unique(pred).size == 1),
                            log_loss=float(log_loss(actual, p, labels=LABELS)),
                            brier_score=float(np.square(p - np.eye(3)[actual]).sum(axis=1).mean()),
                            confusion_matrix=confusion_matrix(actual, pred, labels=LABELS).tolist())
    return output


if __name__ == "__main__":
    records = simulate(history())
    report = dict(class_order=["away", "draw", "home"], warmup=SEASONS[:2],
                  method="Monday UTC expanding refit; CSV scores only; fixed parameters; uncalibrated",
                  ensemble="Equal mean of five learned models", majority="Prior class frequencies",
                  summary=summarize(records),
                  seasons={s: summarize([r for r in records if r["season"] == s]) for s in SEASONS[2:]},
                  weeks=len({r["monday"] for r in records}), forecasts=records)
    Path("research.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    for name, row in report["summary"].items():
        print(f"{name:14} {row['correct']}/{row['n']} acc={row['accuracy']:.3f} "
              f"macro-F1={row['f1']:.3f} log-loss={row['log_loss']:.3f} collapsed={row['collapsed']}")
