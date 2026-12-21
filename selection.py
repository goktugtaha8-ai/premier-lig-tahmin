"""Selection is a ranking rule. Its score is never displayed as probability."""
from math import log
from archive import choices


def select(probs, metrics, history, quality):
    ranked = []
    for task, pick in choices({"probs": probs, "main": "result"}).items():
        p = probs[task]
        audit = metrics[task]
        hits = [r["scores"][task] for r in history if task in r["scores"]]
        acc = audit["accuracy"]
        realized = (sum(hits) + 30 * acc) / (len(hits) + 30)
        lift = acc - audit["baseline"]
        certainty = 1 + sum(x * log(x) for x in p if x) / log(len(p))
        reliability = .45*p[pick] + .2*acc + .2*realized + .15*certainty + .5*lift
        eligible = not audit["collapsed"] and lift > 0
        score = quality * reliability + (1-quality) * realized
        level = "Düşük"
        if eligible and quality >= .85 and score >= .53 and audit["test_rows"] >= 80:
            level = "Orta"
            if score >= .70 and len(hits) >= 50 and realized >= .7:
                level = "Yüksek"
        ranked.append((eligible, not audit["collapsed"], score, task, level))
    return max(ranked)[-2:]
