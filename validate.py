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
    print(card["home"], card["away"], card["main"], card["confidence"], max(card["probs"][card["main"]]))

assert "YSA Laboratuvarı" in page and page.count("<polyline ") == 15
assert page.count("Tüm olasılıklar") == len(cards)
assert all(len(report["training_loss"]) == 3 for report in reports.values())
