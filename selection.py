"""Selection is a ranking rule. Its score is never displayed as probability."""
from math import log
from archive import choices


def legacy(probs, metrics, history, quality):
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


def previous(probs, metrics, history, quality):
    ranked = []
    for task, pick in choices({"probs": probs, "main": "result"}).items():
        p = probs[task]
        audit = metrics[task]
        hits = [r["scores"][task] for r in history if task in r["scores"]]
        acc = audit["accuracy"]
        realized = (sum(hits) + 30 * acc) / (len(hits) + 30)
        lift = acc - audit["baseline"]
        certainty = 1 + sum(x * log(x) for x in p if x) / log(len(p))
        freq = audit.get("class_rates", [audit["baseline"]]*len(p))[pick]
        score = .8*p[pick] + .2*(p[pick]-freq) + lift + .2*(realized-acc) + .1*certainty
        eligible = not audit["collapsed"] and lift > 0
        level = "Düşük"
        if eligible and quality >= .85 and p[pick] >= .60 and audit["test_rows"] >= 80:
            level = "Orta"
            if p[pick] >= .75 and len(hits) >= 50 and realized >= .7:
                level = "Yüksek"
        ranked.append((not audit["collapsed"], score, task, level))
    return max(ranked)[-2:]


PRIMARY = {"result": .40, "over25": .55, "btts": .55}


def select(probs, metrics, history, quality):
    picks = choices({"probs": probs, "main": "result"})
    ranked = []
    for task in PRIMARY:
        audit = metrics[task]
        pick = picks[task]
        p = probs[task][pick]
        if p < PRIMARY[task] or audit["collapsed"]:
            continue
        freq = audit.get("class_rates", [audit["baseline"]]*len(probs[task]))[pick]
        lift = audit["accuracy"] - audit["baseline"]
        hits = [row["scores"][task] for row in history if task in row["scores"]]
        correction = (sum(hits)-len(hits)*audit["accuracy"])/(30+len(hits))
        score = .8*(p-freq) + .2*p + .5*lift + .2*correction
        level = "Düşük"
        if not audit["collapsed"] and quality >= .85 and lift > 0 and p > freq and audit["test_rows"] >= 80:
            if p >= .60:
                level = "Orta"
            if p >= .75 and len(hits) >= 50 and audit["accuracy"]+correction >= .70:
                level = "Yüksek"
        ranked.append((not audit["collapsed"], score, task, level))
    return max(ranked)[-2:] if ranked else (None, "Düşük")


def selection_info(probs, main, metrics):
    if main is None:
        return {"rule": "academic"}
    pick = probs[main].index(max(probs[main]))
    return {"rule": "academic", "frequency": metrics[main]["class_rates"][pick]}
