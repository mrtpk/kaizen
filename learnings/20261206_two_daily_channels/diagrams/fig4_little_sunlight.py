"""Figure 4: the same process on @the.little.sunlight: the sample run, the owner's choices, production.

Source: the Little Sunlight exploration report, content file and re-render record (not public); numbers from
facts.json.
"""

import re

from _facts import SERIES, S
from figkit import table
from svglib import AMBER, EMERALD, INK, VIOLET, Diagram

run, img = S["sample_run"], S["images"]
note = S["rerender_note"]
total = int(re.search(r"(\d+) clips", note).group(1))  # type: ignore[union-attr]
seed_fix = int(re.search(r"fixed (\d+)", note).group(1))  # type: ignore[union-attr]
pick_fix = int(re.search(r"the other (\d+)", note).group(1))  # type: ignore[union-attr]
scores = S["style_mean_director"]


def color(i, j, v):
    if j == 2 and v in ("failed",):
        return AMBER[0]
    if j == 2 and v.startswith("chosen"):
        return EMERALD[0]
    return INK


d = Diagram(width=1100)
d.header("The same process, in one night and then at scale",
         f"{SERIES}  ·  @the.little.sunlight: sample run, decisions, production",
         params=f"sample run {run['days']} days, {run['slides']} slides, "
                f"{run['minutes'] // 60} h {run['minutes'] % 60} min "
                f"·  production {img['raw_images']} images")

y: float = 116
rows1 = [["style", "agent's mean score", "result"],
         ["B gouache", f"{scores['B gouache']}", "as asked, but like many accounts"],
         ["C film photo", f"{scores['C film photo']}", "stock photo on pale palettes"],
         ["D chalk pastel", f"{scores['D chalk pastel']}", "failed"],
         ["E risograph", f"{scores['E risograph']}", "failed"],
         ["F clay diorama", f"{scores['F clay']}", "chosen: the most distinct look"]]
d.panel(y, 72 + 26 * len(rows1), 1, "What did the sample run test?",
        "Three posts in five styles; the agent's own scores did not separate them.")
table(d, y + 84, rows1, [70, 300, 520], color)

y += 92 + 26 * len(rows1)
rows2 = [["decision", "agent's pick", "my choice"],
         ["starting look", "the verses.selah watercolour", "a new look"],
         ["text backing", "the frosted card", "text on the picture"],
         ["first fonts", "the verses.selah fonts", "handwriting fonts"],
         ["font pairing", "Pacifico + Patrick Hand", "Caveat on all slides"],
         ["mascot name", "Pip", "Lumi, the little sunlight"],
         ["handle", "@little.sunlight", "@the.little.sunlight"]]
d.panel(y, 72 + 26 * len(rows2), 2, "Who made the brand decisions?",
        "The owner, from rendered options; the agent's pick lost each time shown here.")
table(d, y + 84, rows2, [70, 300, 620], lambda i, j, v: VIOLET[0] if j == 2 else INK)

y += 92 + 26 * len(rows2)
rows3 = [["step", "count", "note"],
         ["raw images", f"{img['raw_images']}", f"bulk jobs, {img['bulk_failed']} failed"],
         ["made again", f"{total}", "found on contact sheets"],
         ["  fixed by a new seed", f"{seed_fix}", "first round"],
         ["  fixed by a pick", f"{pick_fix}", f"best of {img['candidates_per_clip']} candidates"]]
d.panel(y, 72 + 26 * len(rows3), 3, "What did production need?",
        "Bulk jobs on the self-hosted server, then a check of every image on contact sheets.")
table(d, y + 84, rows3, [70, 300, 520])

y += 92 + 26 * len(rows3)
d.legend(30, y, [(EMERALD, "chosen"), (AMBER, "failed"), (VIOLET, "owner's choice")])
y = d.footnotes(30, y + 40, [
    "Scores are the agent's means over 1-5 for legibility, mood, consistency and match. The independent",
    "reviewer scored lower and gave the useful signal. Simplified: the film photo style was re-tested later.",
])
d.save(height=y + 10)
