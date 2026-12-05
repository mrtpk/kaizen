"""Helper: load facts.json of this post (the numbers snapshot)."""
import json
from pathlib import Path

F = json.loads((Path(__file__).resolve().parent.parent / "facts.json").read_text(encoding="utf-8"))
V, S = F["verses_selah"], F["little_sunlight"]
SERIES = "Two daily channels"
