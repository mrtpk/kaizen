"""Figure 1: how one post is made, from the content file to Instagram (both channels).

Source: the build and publishing records of both channels (not public); numbers from facts.json.
"""

from _facts import SERIES, S, V
from figkit import row
from svglib import AMBER, BLUE, EMERALD, NEUTRAL, VIOLET, Diagram

d = Diagram(width=1100)
d.header("From one content file to one post a day",
         f"{SERIES}  ·  the pipeline that both channels share",
         params=f"{len(V['dataset_rows'])} Reels (@verses.selah)  ·  "
                f"{len(S['day_rows'])} carousels, "
                f"{sum(r['slides'] for r in S['day_rows'])} slides (@the.little.sunlight)")

y: float = 116
d.panel(y, 170, 1, "What is fixed before any picture is made?",
        "All text, scenes, seeds and captions sit in one file per channel, and code checks it.")
row(d, y + 74, [
    ("content file", ["one entry per day", "text, scene, seed, caption"], BLUE),
    ("checks", ["word rules, similarity", "validation block, hashes"], AMBER),
    ("approval", ["I approve the samples", "reviewer agents read the rest"], VIOLET),
], NEUTRAL[0])

y += 190
d.panel(y, 170, 2, "How are the pictures made?",
        "Pictures without text come from a self-hosted server; the text is set in code.")
row(d, y + 74, [
    ("images", ["batches, one model load", "no text in the picture"], BLUE),
    ("contact sheets", ["images checked by eye", "bad ones made again"], AMBER),
    ("compose", ["text, font, handle in code", "Reel: + music, slow push"], EMERALD),
], NEUTRAL[0])

y += 190
d.panel(y, 170, 3, "How does a post reach Instagram?",
        "A checked package goes to a cloud folder; a small cloud server posts one a day.")
row(d, y + 74, [
    ("post package", ["slides or video, caption", "carousels: sha256 per file"], EMERALD),
    ("cloud folder", ["zips of finished posts", "the server fetches them"], BLUE),
    ("publisher", ["one post per UTC day", "halts on any mismatch"], AMBER),
], NEUTRAL[0])

y += 190
d.legend(30, y, [(BLUE, "data and files"), (AMBER, "gates"), (EMERALD, "output"), (VIOLET, "people")])
y = d.footnotes(30, y + 40, [
    "Simplified: @verses.selah keeps its captions in a separate file; @the.little.sunlight keeps them in post.json.",
    "The music bed of a Reel is made on the same server. The carousels have no music.",
])
d.save(height=y + 10)
