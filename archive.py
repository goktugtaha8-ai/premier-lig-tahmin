"""First pre-match forecast wins. Only outcomes can be added later."""
import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path


def key(card):
    return card["season"], card["home"], card["away"]


def kickoff(card):
    dt = datetime.fromisoformat(card["kickoff"].replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def choices(card):
    sizes = dict(result=3, over25=2, btts=2, home_goal=2, away_goal=2)
    probs = card["probs"]
    if (card["main"] not in sizes and not (card["main"] is None and card.get("rule") == "academic")) or set(probs) != set(sizes):
        raise ValueError("Eksik tahmin kategorisi")
    picks = {}
    for task, size in sizes.items():
        p = probs[task]
        if (len(p) != size or not all(0 <= x <= 1 for x in p)
                or not math.isclose(sum(p), 1, abs_tol=1e-6)):
            raise ValueError(f"Geçersiz olasılıklar: {task}")
        picks[task] = max(range(size), key=p.__getitem__)
    return picks


def update(path, cards, results, *, now=None):
    """results maps (season, home, away) to final goals. Naive ISO times mean UTC."""
    now = now or datetime.now(timezone.utc)
    path = Path(path)
    rows = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    seen = {key(row) for row in rows}
    if len(seen) != len(rows):
        raise ValueError("Arşivde mükerrer maç")
    for row in rows:
        k = key(row)
        if row["scores"] or k not in results or kickoff(row) > now:
            continue
        try:
            h, a = results[k]
            if any(int(g) != g or g < 0 for g in (h, a)):
                raise ValueError
            h, a = int(h), int(a)
        except (TypeError, ValueError, OverflowError):
            logging.warning("Geçersiz maç sonucu: %s", k)
            continue
        actual = dict(result=2 if h > a else int(h == a), over25=h+a >= 3,
                      btts=min(h, a) > 0, home_goal=h > 0, away_goal=a > 0)
        row["scores"] = {t: i == actual[t] for t, i in choices(row).items()}
        row["goals"] = [h, a]
        row["scored_at"] = now.isoformat()
    for card in cards:
        k = key(card)
        if k in seen or k in results or kickoff(card) <= now:
            continue
        choices(card)
        rows.append(dict(card, created_at=now.isoformat(), scores={}))
        seen.add(k)
    data = json.dumps(rows, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(data, encoding="utf-8")
    tmp.replace(path)
    return rows
