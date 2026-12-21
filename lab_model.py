"""Chronological MLP forecasts. Result order: away, draw, home. Binary: no, yes."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, log_loss, precision_recall_fscore_support
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def _boundary(times, fraction):
    # Keep simultaneous kickoffs together.
    unique = np.unique(times)
    if len(unique) < 2:
        raise ValueError("At least two distinct kickoff times required")
    return int(np.searchsorted(times, unique[max(1, int(len(unique) * fraction))]))


def _networks(x, y, times, classes, config):
    width, alpha, balance, method = config
    cut = _boundary(times, .82)
    if any(len(np.unique(part)) != classes for part in (y[:cut], y[cut:])):
        raise ValueError("Missing class in training or calibration window")
    mean = x.iloc[:cut].mean().fillna(0.)
    scaler = StandardScaler().fit(x.iloc[:cut].fillna(mean))

    def transform(frame):
        return scaler.transform(frame.fillna(mean))

    indices = np.arange(cut)
    if balance:
        # Resample the training prefix only. Calibration retains natural prevalence.
        rng = np.random.default_rng(42)
        size = np.bincount(y[:cut]).max()
        for label in range(classes):
            group = np.flatnonzero(y[:cut] == label)
            indices = np.r_[indices, rng.choice(group, size - len(group))]
        rng.shuffle(indices)
    models = []
    scaled = transform(x.iloc[indices])
    for seed in (42, 73, 109):
        model = MLPClassifier(hidden_layer_sizes=(width,), activation="tanh", alpha=alpha,
                              random_state=seed, max_iter=400, tol=.0005)
        models.append(model.fit(scaled, y[indices]))

    def logits(frame):
        features = transform(frame)
        p = np.mean([m.predict_proba(features) for m in models], axis=0)
        return np.log(np.clip(p[:, 1:], 1e-8, 1)) - np.log(np.clip(p[:, :1], 1e-8, 1))

    return logits, cut, [m.loss_curve_ for m in models]


def _fit(x, y, times, classes, config, cache=None, diagnostics=None):
    # Cache belongs to one target and one selection run. Only calibration differs.
    key = (len(y), *config[:3])
    if cache is None:
        cache = {}
    if key not in cache:
        cache[key] = _networks(x, y, times, classes, config)
    logits, cut, curves = cache[key]
    if diagnostics is not None:
        diagnostics["training_loss"] = [[float(v) for v in curve] for curve in curves]
    method = config[3]
    if method == "temperature":
        from scipy.optimize import minimize_scalar
        from scipy.special import softmax
        def calibrated(z, t):
            return softmax(np.column_stack((np.zeros(len(z)), z)) / t, axis=1)
        z = logits(x.iloc[cut:])
        optimum = minimize_scalar(lambda t: log_loss(y[cut:], calibrated(z, t)),
                                  bounds=(.25, 8), method="bounded")
        return lambda frame: calibrated(logits(frame), optimum.x)
    calibration = LogisticRegression(max_iter=500).fit(logits(x.iloc[cut:]), y[cut:])
    return lambda frame: calibration.predict_proba(logits(frame))


def _select(x, y, times, classes):
    cuts = [_boundary(times, f) for f in (.6, .8)] + [len(y)]
    scores = []
    cache = {}
    for config in ((8, .5, False, "logistic"), (16, 1., True, "logistic"),
                   (8, .5, False, "temperature")):
        folds = []
        for start, end in zip(cuts, cuts[1:]):
            predict = _fit(x.iloc[:start], y[:start], times[:start], classes, config, cache)
            probs = predict(x.iloc[start:end])
            pred = probs.argmax(axis=1)
            folds.append({
                "training_and_calibration_rows": start,
                "validation_rows": end - start,
                "log_loss": float(log_loss(y[start:end], probs, labels=list(range(classes)))),
                "collapsed": bool(np.unique(pred).size == 1),
            })
        scores.append({"config": list(config), "folds": folds})
    # A constant classifier fails even if the majority class is common.
    best = min(scores, key=lambda s: (sum(f["collapsed"] for f in s["folds"]),
                                      sum(f["log_loss"] for f in s["folds"])))
    return best["config"], scores


def _audit(x, y, times, split, classes):
    labels = list(range(classes))
    history, actual = y[:split], y[split:]
    past, test = x.iloc[:split], x.iloc[split:]
    config, scores = _select(past, history, times[:split], classes)
    diagnostics = {}
    forecast = _fit(past, history, times[:split], classes, config, diagnostics=diagnostics)
    probs = forecast(test)
    pred = probs.argmax(axis=1)
    mean = past.mean().fillna(0.)
    scale = StandardScaler().fit(past.fillna(mean))
    logistic = LogisticRegression(max_iter=500).fit(scale.transform(past.fillna(mean)), history)
    reference = logistic.predict_proba(scale.transform(test.fillna(mean)))
    majority = int(np.bincount(history).argmax())
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, pred, labels=labels, average=None, zero_division=0)
    # Conventional binary Brier; multiclass uses the sum across all classes.
    squared = np.square(probs - np.eye(classes)[actual])
    collapsed = np.unique(pred).size == 1
    return {
        "test_rows": len(actual), "training_and_calibration_rows": split,
        "training_rows": _boundary(times[:split], .82),
        "class_order": labels, "support": support.tolist(),
        "accuracy": float(np.mean(pred == actual)),
        "baseline": float(np.mean(actual == majority)), "majority_class": majority,
        "logistic_accuracy": float(np.mean(reference.argmax(axis=1) == actual)),
        "logistic_log_loss": float(log_loss(actual, reference, labels=labels)),
        "balanced_accuracy": float(recall[support > 0].mean()),
        "precision": float(precision.mean()), "recall": float(recall.mean()),
        "f1": float(f1.mean()), "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(), "per_class_f1": f1.tolist(),
        "brier_score": float(squared[:, 1].mean() if classes == 2 else squared.sum(axis=1).mean()),
        "log_loss": float(log_loss(actual, probs, labels=labels)),
        "confusion_matrix": confusion_matrix(actual, pred, labels=labels).tolist(),
        "collapsed": bool(collapsed), "constant_class": int(pred[0]) if collapsed else None,
        **diagnostics, "selected_config": config, "walk_forward": scores,
    }


def train(D, FULL, test_season=None):
    """Select on expanding historical windows, freeze for audit, then refit for future games."""
    data = D.sort_values("kickoff", kind="stable").reset_index(drop=True)
    if data.empty or data[["kickoff", "hg", "ag", "y"]].isna().any().any():
        raise ValueError("Only completed matches with known kickoff can be used")
    if set(FULL) & {"hg", "ag", "y"} or any(c.startswith("y_") for c in FULL):
        raise ValueError("Match outcome in predictors")
    if test_season is None or not (data.season == test_season).any():
        test_season = data.season.iloc[-1]
    mask = (data.season == test_season).to_numpy()
    split = int(np.flatnonzero(mask)[0])
    times = data.kickoff.to_numpy()
    if not split or not mask[split:].all() or times[split - 1] >= times[split]:
        raise ValueError("Test season must follow all training fixtures")
    x = data[FULL].replace([np.inf, -np.inf], np.nan)
    targets = {
        "result": data.y, "over25": data.hg + data.ag > 2,
        "btts": (data.hg > 0) & (data.ag > 0),
        "home_goal": data.hg > 0, "away_goal": data.ag > 0,
    }
    metrics, models = {}, {}
    for task, target in targets.items():
        y = target.to_numpy(dtype=int)
        classes = 3 if task == "result" else 2
        report = _audit(x, y, times, split, classes)
        report["class_rates"] = (np.bincount(y[:split], minlength=classes)/split).tolist()
        report["test_season"] = str(test_season)
        metrics[task] = report
        models[task] = _fit(x, y, times, classes, report["selected_config"])

    def predict(frame):
        if frame.empty:
            return []
        future = frame[FULL].replace([np.inf, -np.inf], np.nan)
        by_task = {key: model(future).tolist() for key, model in models.items()}
        return [{key: values[i] for key, values in by_task.items()} for i in range(len(frame))]

    return predict, metrics
