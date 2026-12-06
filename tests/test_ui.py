"""Static checks on the web UI (app/static/index.html)."""
import re
from pathlib import Path

INDEX = Path(__file__).resolve().parents[1] / "app" / "static" / "index.html"


def _html() -> str:
    return INDEX.read_text(encoding="utf-8")


def test_result_card_does_not_move_under_the_cursor():
    # Regression: after "How many orders are there?" returned results, the card
    # holding the table vibrated. A mousemove tilt read getBoundingClientRect()
    # of the already-transformed card (feedback loop), and :hover lifted it out
    # from under the cursor near its edges (hover flip-flop).
    html = _html()
    assert "mousemove" not in html
    hover = re.search(r"\.card-3d:hover\s*\{([^}]*)\}", html)
    assert hover is None or "transform" not in hover.group(1)
