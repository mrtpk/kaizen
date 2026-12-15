"""Figure 1: the recipe and the gain of each step on set B-new (deployed mode).

Values: eel_round2.py (B_e2e, A_e2e in study_results.json, from the detection dumps and the labels).
"""

from _eel2 import SERIES_NAME, bars, post
from svglib import BLUE, MUTE, NEUTRAL, VIOLET, Diagram

p = post()
d0 = p.load()
B, A, n = d0["B_e2e"], d0["A_e2e"], d0["set_B_new"]["eels"]
P, K = B["weights__eel_weights_20261107"]["B_new"], B["r15__ckpt__o2_n3s16_1"]["B_new"]
s3, s4 = B["r10__ckpt__i_F2_0.5"]["B_new"], B["r12__ckpt__N300_100_0.5"]["B_new"]
LO = 450

d = Diagram(width=1100)
d.header("A blend gives the largest step; the head edit gives the last",
         f"{SERIES_NAME}  ·  the eel detector, round 2  ·  set B-new: 10,970 frames no model was chosen on",
         params=f"deployed mode (predict(), NMS-free head)  ·  eels found of {n}  ·  conf 0.25  ·  "
                "sequential steps, not an ablation")
y1, h1 = 120, 255
d.panel(y1, h1, 1, "What does each step add at conf 0.25?",
        f"Step 3 +{s3['0.25'][0] - P['0.25'][0]}, step 4 {s4['0.25'][0] - s3['0.25'][0]:+d}, "
        f"step 5 +{K['0.25'][0] - s4['0.25'][0]}. Every model has 1 false-alarm frame.")
end = bars(d, y1 + 76, [
    ("production", P["0.25"][0], f"{P['0.25'][0]} / {P['0.25'][1]}", NEUTRAL[0]),
    ("1-2  task vector + stride-8 bias", LO, "no detections (set A)", MUTE),
    ("3  fine-tune, blend back at 0.5", s3["0.25"][0], f"{s3['0.25'][0]} / {s3['0.25'][1]}", VIOLET[0]),
    ("4  300 epochs, epoch 100, blend 0.5", s4["0.25"][0], f"{s4['0.25'][0]} / {s4['0.25'][1]}", VIOLET[0]),
    ("5  head edit, stride 8 and 16", K["0.25"][0], f"{K['0.25'][0]} / {K['0.25'][1]}", BLUE[0]),
], 540, lo=LO, bw=480)
y2, h2 = y1 + h1 + 20, 230
d.panel(y2, h2, 2, "Does the gain hold at every threshold?",
        f"Yes: +{K['0.05'][0] - P['0.05'][0]}, +{K['0.10'][0] - P['0.10'][0]} and "
        f"+{K['0.25'][0] - P['0.25'][0]} eels, with the same single false-alarm frame.")
rows = []
for c in ("0.05", "0.10", "0.25"):
    rows.append((f"production @{c}", P[c][0], f"{P[c][0]} / {P[c][1]}", NEUTRAL[0]))
    rows.append((f"final model @{c}", K[c][0], f"{K[c][0]} / {K[c][1]}", BLUE[0]))
bars(d, y2 + 70, rows, 560, lo=LO, bw=480, pitch=25)
y = y2 + h2 + 20
d.legend(30, y, [(BLUE, "final model"), (VIOLET, "intermediate step"), (NEUTRAL, "production")])
end = d.footnotes(30, y + 40, [
    f"Bars start at {LO} eels. Text: eels found / empty frames with a false alarm (of 10,384).",
    "Steps 1-2 were not scored on set B-new; on set A their NMS-free head gives no detection at any threshold.",
])
d.save(height=end + 10)
