"""Figure 3: the audio step sweep of @verses.selah round 3, seen by two metrics.

Source: verses.selah round 3 findings (not public); the rows are in facts.json (round3_sweep_rows).
"""

from _facts import SERIES, V
from svglib import AMBER, BLUE, MUTE, NEUTRAL, PINK, Diagram

rows = V["round3_sweep_rows"]
XS = [150 + i * 140 for i in range(len(rows))]


def chart(d, y, key, lo, hi, col, unit, h=150):
    """One small line chart over the step counts; lower values are drawn lower."""
    d.line(110, y + h, 1050, y + h, NEUTRAL[0])
    pts = []
    for x, r in zip(XS, rows):
        v = r[key]
        py = y + h - (v - lo) / (hi - lo) * h
        pts.append((x, py))
        d.text(x, y + h + 20, str(r["steps"]), 12, MUTE, anchor="middle", mono=True)
        d.text(x, py - 12, f"{v}", 12, col[0], anchor="middle", mono=True)
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
        d.line(x1, y1, x2, y2, col[0], sw=2)
    for x, py in pts:
        d.circle(x, py, 4.5, col[0])
    d.text(110, y + h + 40, f"denoising steps  ·  {unit}", 12, MUTE)
    return y + h + 48


d = Diagram(width=1100)
d.header("The first noise metric measured rumble that nobody hears",
         f"{SERIES}  ·  @verses.selah round 3: 7 music beds at 7 step counts",
         params="same prompts and seeds at every step count  ·  lower floor = less noise")

y: float = 116
d.panel(y, 290, 1, "What did the first noise metric say?",
        f"The floor fell to 500 steps and jumped back at 1000; "
        f"{V['round3']['subsonic_share_pct']} % of it sat below 20 Hz.")
chart(d, y + 80, "floor_dbfs", -64.5, -58.5, BLUE, "unweighted noise floor, dBFS")

y += 310
d.panel(y, 290, 2, "What does a weighting like the ear's say?",
        "A-weighted, 1000 steps has the lowest floor of all: the rumble is not audible.")
chart(d, y + 80, "floor_dba", -82.5, -74.5, PINK, "A-weighted noise floor, dBA")

y += 310
d.panel(y, 290, 3, "Then why did 1000 steps sound worse?",
        "Energy above 12 kHz more than doubles: bright artefacts that no floor metric sees.")
chart(d, y + 80, "hf_pct", 0.6, 2.5, AMBER, "share of energy above 12 kHz, %")

y += 310
d.legend(30, y, [(BLUE, "unweighted floor"), (PINK, "A-weighted floor"), (AMBER, "high-frequency energy")])
y = d.footnotes(30, y + 40, [
    "Simplified: means over 7 beds; 150, 175 and 200 steps are left out. The x axis is in order, not to scale.",
    f"The fix that worked was spectral subtraction "
    f"(+{V['round3']['denoise_net_dba']['spectral subtraction 14 dB']:.1f} dBA net),"
    f" not a filter (low-pass +{V['round3']['denoise_net_dba']['low-pass 12 kHz']} dBA).",
])
d.save(height=y + 10)
