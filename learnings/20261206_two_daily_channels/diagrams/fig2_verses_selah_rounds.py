"""Figure 2: what the model testbed and the three style rounds of @verses.selah decided.

Source: the testbed notes and the round 1-3 findings of verses.selah (not public); numbers from facts.json.
"""

from _facts import SERIES, V
from figkit import table
from svglib import AMBER, EMERALD, INK, Diagram

r1, r2, r3 = V["round1"], V["round2"], V["round3"]
COLS = [70, 250, 470, 690]


def color(i, j, v):
    return EMERALD[0] if j == 1 else (AMBER[0] if j == 2 else INK)


d = Diagram(width=1100)
d.header("Four steps from a model test to a locked spec",
         f"{SERIES}  ·  @verses.selah: the testbed and three style rounds",
         params=f"testbed {sum(V['testbed_models'].values())} models  ·  round 1 {r1['images']} images, "
                f"{r1['videos']} videos  ·  round 2 {r2['backgrounds']} images  ·  "
                f"round 3 {r3['opacity_stills']} stills")

y: float = 116
rows1 = [["question", "kept", "dropped", "why"],
         ["video or still?", "still + slow push", "generated video",
          f"open models trained on ~{V['testbed_video_native_s']['LTX-2.5']} s clips"],
         ["music model", "ACE-Step", "MiniMax Music 3",
          f"{r1['minimax_len_min_s']}-{r1['minimax_len_max_s']:.0f} s for a {r1['requested_len_s']:.0f} s ask"],
         ["image model", "HiDream, FLUX.3", "Qwen-Image", "weakest watercolour"],
         ["image style", "watercolour, full bleed", f"{r1['styles'] - 1} other styles", "my pick from the sheets"],
         ["motifs", "one per verse", f"{r1['distinct_motifs']} shared motifs", "same motif + seed = same image"]]
d.panel(y, 72 + 26 * len(rows1), 1, "What did the testbed and round 1 rule out?",
        "Wide and cheap: many models and styles, judged on contact sheets.")
table(d, y + 84, rows1, COLS, color)

y += 92 + 26 * len(rows1)
rows2 = [["question", "kept", "dropped", "why"],
         ["layout", "card", "bare text", f"failed at {r2['quote_chars_min']} and {r2['quote_chars_max']} chars"],
         ["model per motif", "HiDream first", "none", "FLUX washed out common motifs"],
         ["type size cap", f"{r2['type_cap_new_px']} px", f"{r2['type_cap_old_px']} px",
          "short verses stopped growing"]]
d.panel(y, 72 + 26 * len(rows2), 2, "What did round 2 settle?",
        f"A length ladder: the shortest, median and longest of all {len(V['dataset_rows'])} verses.")
table(d, y + 84, rows2, COLS, color)

y += 92 + 26 * len(rows2)
rows3 = [["question", "kept", "dropped", "why"],
         ["card", f"frosted, {r3['chosen_opacity_pct']} %, {r3['blur_px']} px blur", "flat tint",
          f"flat needs {r3['flat_needs_pct']} % to hide clutter"],
         ["audio noise", "spectral subtraction", "low-pass, high-pass", "noise is flat across the band"],
         ["audio steps", "a measured sweep", "1000 steps", "bright artefacts above 12 kHz"]]
d.panel(y, 72 + 26 * len(rows3), 3, "What did round 3 settle?",
        "The card and the audio, and then one locked spec file for production.")
table(d, y + 84, rows3, COLS, color)

y += 92 + 26 * len(rows3)
d.legend(30, y, [(EMERALD, "kept"), (AMBER, "dropped")])
y = d.footnotes(30, y + 40, [
    "Simplified: each round also had a music listening test and a font sheet. Production later moved the audio",
    "steps to the range the model was distilled for (see the text).",
])
d.save(height=y + 10)
