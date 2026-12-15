"""Figure 2: the protected head edit on every base, and its protection on the fit anchors.

Values: eel_round2.py (A_e2e, B_e2e, head_edit_gains in study_results.json; gains from the cv/r15 queue logs).
"""

from _eel2 import SERIES_NAME, bars, post
from svglib import BLUE, PINK, Diagram

p = post()
d0 = p.load()
A, B, G = d0["A_e2e"], d0["B_e2e"], d0["head_edit_gains"]
PAIRS = [("N300_100_0.5", "r12__ckpt__N300_100_0.5", "r15__ckpt__o2_n3s16_1"),
         ("L300_50_0.5", "r11__ckpt__L300_50_0.5", "r15__ckpt__o_l3s16_1"),
         ("Blend600", "r13__ckpt__blend600", "r15__ckpt__o_b6s16_1"),
         ("fw1s16_1", "r11__ckpt__fw1s16_1", "r15__ckpt__o_fws16_1"),
         ("N300_150_0.5", "r12__ckpt__N300_150_0.5", "r16__ckpt__o2_n150s16_1"),
         ("L300_100_0.25", "r11__ckpt__L300_100_0.25", "r16__ckpt__o2_l100qs16_1"),
         ("N300_50_0.25", "r12__ckpt__N300_50_0.25", "r16__ckpt__o2_n50qs16_1")]

d = Diagram(width=1100)
d.header("The head edit adds eels on every base",
         f"{SERIES_NAME}  ·  the eel detector, round 2  ·  protected closed-form edit of the NMS-free head",
         params="d = (Cov_N + λI)^-1 (μ_P − μ_N)  ·  w += βd  ·  b −= βd·μ_N  ·  stride 8 then stride 16")
rows, gains = [], []
for name, base, ed in PAIRS:
    gb, ge = A[base]["A"]["0.25"], A[ed]["A"]["0.25"]
    g = ge[0] - gb[0]
    gains.append(g)
    txt = f"+{g}  (false alarms {gb[1]} -> {ge[1]})"
    if base in B and ed in B:
        txt += f"  B-new +{B[ed]['B_new']['0.25'][0] - B[base]['B_new']['0.25'][0]}"
    rows.append((f"base {name}", g, txt, BLUE[0]))
y1, h1 = 120, 330
d.panel(y1, h1, 1, "How many eels does the edit add at conf 0.25 on set A?",
        f"+{min(gains)} to +{max(gains)} on {len(gains)} bases, with the false-alarm count unchanged.")
bars(d, y1 + 74, rows, 16, lw=200, bw=420, pitch=34)
s8 = G["o2_n3_2"]
y2, h2 = y1 + h1 + 20, 230
d.panel(y2, h2, 2, "Stride 8, δ 2: how much does the edit lift background anchors?",
        f"On average 0, by design. But the top 0.01 % gain {s8['gain_N_q9999']:.2f}, "
        f"more than the small eels' {s8['gain_P_mean']:.2f}.")
bars(d, y2 + 74, [
    ("small eels, mean", s8["gain_P_mean"], f"+{s8['gain_P_mean']:.2f}", BLUE[0]),
    ("background, 99.9th percentile", s8["gain_N_q999"], f"+{s8['gain_N_q999']:.2f}", PINK[0]),
    ("background, 99.99th percentile", s8["gain_N_q9999"], f"+{s8['gain_N_q9999']:.2f}", PINK[0]),
    ("background, max", s8["gain_N_max"], f"+{s8['gain_N_max']:.2f}", PINK[0]),
], 5.5, lw=260, bw=480, pitch=32)
y = y2 + h2 + 20
d.legend(30, y, [(BLUE, "small eels"), (PINK, "background anchors")])
end = d.footnotes(30, y + 40, [
    "Panel 1: deployed mode, eels found of 445. Panel 2: logit gains on the training anchors the edit was fit on.",
    "P: anchors inside small eels (long side ≤ 80 px). N: anchors of eel-erased empty frames plus a 5 % sample.",
])
d.save(height=end + 10)
