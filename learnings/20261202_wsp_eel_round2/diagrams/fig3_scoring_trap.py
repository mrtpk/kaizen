"""Figure 3: the same weights under three scorings (set A, conf 0.25).

Values: eel_round2.py (A_val_o2m, A_o2m_predict, A_e2e in study_results.json).
"""

from _eel2 import SERIES_NAME, bars, post
from svglib import AMBER, BLUE, NEUTRAL, Diagram

p = post()
d0 = p.load()
V, O, E = d0["A_val_o2m"], d0["A_o2m_predict"], d0["A_e2e"]
t = "r11__runs__L600__last"
v, o, e = V[t]["A"]["0.25"], O[t]["A"]["0.25"], E[t]["A"]["0.25"]
f = "r11__ckpt__fw1s16_1"
fv, fe, be = V[f]["A"]["0.25"], E[f]["A"]["0.25"], E["r10__ckpt__i_F2_0.5"]["A"]["0.25"]

d = Diagram(width=1100)
d.header("Score the way you deploy",
         f"{SERIES_NAME}  ·  the eel detector, round 2  ·  set A, 9,043 empty frames, 445 eels, conf 0.25",
         params="val(): 544 x 320 canvas, 16 px grey per side  ·  predict(): 512 x 288, no padding")
y1, h1 = 120, 210
d.panel(y1, h1, 1, "How many empty frames does the raw 600-epoch model flag?",
        f"{v[1]:,} under val(), {o[1]} under predict(), {e[1]} in deployed mode. The padding made most of them.")
bars(d, y1 + 76, [
    ("val(), NMS head", v[1], f"{v[1]:,}", AMBER[0]),
    ("predict(), NMS head", o[1], f"{o[1]}", AMBER[0]),
    ("predict(), NMS-free head (deployed)", e[1], f"{e[1]}", BLUE[0]),
], 3500, lw=300, bw=480)
y2, h2 = y1 + h1 + 20, 210
d.panel(y2, h2, 2, "What do edits of the NMS head do in deployment?",
        f"Nothing: with them {fe[0]} eels / {fe[1]} alarm, the same as the unedited base ({be[0]} / {be[1]}).")
bars(d, y2 + 76, [
    ("NMS-head edits, scored with NMS head", fv[0], f"{fv[0]} / {fv[1]}", AMBER[0]),
    ("NMS-head edits, deployed", fe[0], f"{fe[0]} / {fe[1]}", BLUE[0]),
    ("base without edits, deployed", be[0], f"{be[0]} / {be[1]}", NEUTRAL[0]),
], 420, lw=300, bw=480, lo=350)
y = y2 + h2 + 20
d.legend(30, y, [(AMBER, "how rounds 02-13 scored"), (BLUE, "how the model is deployed"), (NEUTRAL, "reference")])
end = d.footnotes(30, y + 40, [
    "Panel 1: false-alarm frames of 9,043. Panel 2: eels found / false-alarm frames; bars start at 350 eels.",
    "Model of panel 2: fw1s16_1 (round 11b), protected edits on the one-to-many head; base: i_F2_0.5.",
])
d.save(height=end + 10)
