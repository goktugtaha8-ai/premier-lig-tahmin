"""Verify generated publication against the immutable journal."""
import json
from datetime import datetime, timezone
from pathlib import Path
from archive import choices, key, kickoff
from panel import match_card

out = Path("docs")
cards = json.loads((out/"cards.json").read_text(encoding="utf-8"))
history = json.loads((out/"archive.json").read_text(encoding="utf-8"))
locked = {key(r): r for r in history}
page = (out/"index.html").read_text(encoding="utf-8")
assert len(history) == len(locked)
assert "Model analizi" in page and page.count("<article>") == len(cards)
assert len({key(c) for c in cards}) == len(cards)
for card in cards:
    choices(card)
    assert kickoff(card) > datetime.now(timezone.utc)
    assert match_card(card) in page
    for field in ("main", "confidence", "probs"):
        assert card[field] == locked[key(card)][field]
print(f"{len(cards)} maç kartı, {len(history)} arşiv kaydı doğrulandı.")

reports = json.loads((out/"tahmin_metrikleri.json").read_text(encoding="utf-8"))["tasks"]
for name, report in reports.items():
    print(name, {k: report[k] for k in ("test_rows","accuracy","baseline","logistic_accuracy","collapsed","log_loss")})
for card in cards:
    print(card["home"], card["away"], card["main"], card["confidence"], max(card["probs"][card["main"]]) if card["main"] else None)

assert "YSA Laboratuvarı" in page and page.count("<polyline ") == 15
assert page.count("Tüm olasılıklar") == len(cards)
assert all(len(report["training_loss"]) == 3 for report in reports.values())

if (out/"hafta17.html").exists():
    sample = json.loads((out/"hafta17.json").read_text(encoding="utf-8"))
    preview_html = (out/"hafta17.html").read_text(encoding="utf-8")
    assert len(sample) == len(set(map(key,sample))) == preview_html.count("<article>")
    for c in sample:
        assert c["gw"] == 17 and choices(c) and match_card(c) in preview_html
        print("GW17", c["home"], c["away"], c["main"], choices(c)[c["main"]], max(c["probs"][c["main"]]))
    if cards and cards[0]["gw"] == 16:
        assert not set(map(key,sample)).intersection(locked)

    revised = json.loads((out/"hafta17-v2.json").read_text(encoding="utf-8"))
    view = (out/"hafta17-v2.html").read_text(encoding="utf-8")
    for old, new in zip(sample, revised, strict=True):
        assert key(old)==key(new) and old["probs"]==new["probs"]
        assert match_card(new) in view
        print("NEW17", new["home"],new["main"],choices(new)[new["main"]],max(new["probs"][new["main"]]))

    academic = json.loads((out/"hafta17-ysa.json").read_text(encoding="utf-8"))
    view = (out/"hafta17-ysa.html").read_text(encoding="utf-8")
    for old, new in zip(sample, academic, strict=True):
        k = new["main"]
        assert key(old)==key(new) and old["probs"]==new["probs"]
        assert k in ("result","over25","btts") and match_card(new) in view
        assert "Yardımcı istatistikler" in match_card(new)
        print("YSA17",new["home"],k,choices(new)[k],max(new["probs"][k]))

    from selection import PRIMARY
    limited = json.loads((out/"hafta17-esik.json").read_text(encoding="utf-8"))
    view = (out/"hafta17-esik.html").read_text(encoding="utf-8")
    for old, new in zip(sample,limited,strict=True):
        k = new["main"]
        assert choices(new) and key(old)==key(new) and old["probs"]==new["probs"]
        assert match_card(new) in view
        assert k is None or max(new["probs"][k]) >= PRIMARY[k]
        print("LIMIT17", new["home"], k)

    current = json.loads((out/"hafta17-esik50.json").read_text(encoding="utf-8"))
    view = (out/"hafta17-esik50.html").read_text(encoding="utf-8")
    assert "en az %50" in view and "Düşük güven" not in view
    for old, new in zip(sample, current, strict=True):
        k = new["main"]
        assert choices(new) and key(old)==key(new) and old["probs"]==new["probs"]
        assert match_card(new) in view
        assert k is None or max(new["probs"][k]) >= PRIMARY[k]
