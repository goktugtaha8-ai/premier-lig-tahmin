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
from sklearn.cluster import KMeans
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
    # RBF hidden units, multinomial readout. Centres see past matches only.
    centres = KMeans(n_clusters=24, random_state=42, n_init=3).fit(x)
    def hidden(z):
        return np.exp(-centres.transform(z)**2 / 8)
    probs["rbf"] = LogisticRegression(max_iter=500).fit(hidden(x), y).predict_proba(hidden(future))
    # Gaussian PNN with empirical priors and GRNN with the same width.
    dist = ((future[:,None,:] - x[None,:,:])**2).sum(axis=2)
    weights = np.exp(-(dist - dist.min(axis=1, keepdims=True)) / 4.5)
    weights /= weights.sum(axis=1, keepdims=True)
    probs["pnn"] = weights @ np.eye(3)[y]
    return probs, weights @ goals, goals.mean(axis=0)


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
            predictions, grnn, prior = fit_week(features, scores, current)
            for i, r in enumerate(games):
                records.append(dict(season=r.season, monday=week.date().isoformat(),
                                    kickoff=r.kickoff.isoformat(), home=r.home_team, away=r.away_team,
                                    actual_goals=[int(r.hg), int(r.ag)], grnn=grnn[i].tolist(), prior=prior.tolist(),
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


def regression(records):
    out = {}
    for key in ("grnn", "prior"):
        errors = np.array([r[key] for r in records]) - np.array([r["actual_goals"] for r in records])
        out[key] = dict(mae=np.abs(errors).mean(axis=0).tolist(),
                        rmse=np.sqrt((errors**2).mean(axis=0)).tolist())
    return out


def profiles(data):
    # Descriptive only. Never supplied to any forecaster.
    teams = defaultdict(list)
    for row in data[data.season == SEASONS[-1]].itertuples():
        for team, gf, ga in ((row.home_team,row.hg,row.ag),(row.away_team,row.ag,row.hg)):
            teams[team].append([gf, ga, 3 if gf>ga else int(gf==ga)])
    means = np.array([np.mean(t, axis=0) for t in teams.values()])
    values = StandardScaler().fit_transform(means)
    grid = np.array([[0,0],[0,1],[1,0],[1,1]])
    rng = np.random.default_rng(42)
    nodes = values[rng.choice(len(values), 4, replace=False)].copy()
    def closest(v):
        return int(np.argmin(((nodes-v)**2).sum(axis=1)))
    for epoch in range(100):
        for v in rng.permutation(values):
            d = ((grid-grid[closest(v)])**2).sum(axis=1)
            rate = .4 * .1**(epoch/99)
            radius = 1.2 * .2**(epoch/99)
            nodes += rate * np.exp(-d[:,None]/(2*radius**2)) * (v-nodes)
    return {team:dict(node=closest(v)+1, matches=len(teams[team]), goals_for=float(m[0]),
                      goals_against=float(m[1]), points=float(m[2]))
            for team, v, m in zip(teams,values,means)}


if __name__ == "__main__":
    data = history()
    records = simulate(data)
    assert len(records) == int(data.season.isin(SEASONS[2:]).sum())
    assert all(r["training_rows"] == int((data.week < pd.Timestamp(r["monday"], tz="UTC")).sum()) for r in records)
    assert all(len(r["probabilities"]) == 9 and min(r["grnn"]) >= 0 for r in records)
    report = dict(class_order=["away", "draw", "home"], warmup=SEASONS[:2],
                  method="Monday UTC expanding refit; CSV scores only; fixed parameters; uncalibrated",
                  ensemble="Equal mean of five learned models", majority="Prior class frequencies",
                  regression=regression(records), som=profiles(data), summary=summarize(records),
                  seasons={s: summarize([r for r in records if r["season"] == s]) for s in SEASONS[2:]},
                  weeks=len({r["monday"] for r in records}), forecasts=records)
    Path("research.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    for name, row in report["summary"].items():
        print(f"{name:14} {row['correct']}/{row['n']} acc={row['accuracy']:.3f} "
              f"macro-F1={row['f1']:.3f} log-loss={row['log_loss']:.3f} collapsed={row['collapsed']}")

    print("GOALS", report["regression"])
    print("SOM", {k: [t for t, v in report["som"].items() if v["node"]==k] for k in range(1,5)})
    print("WEEKS", report["weeks"])
