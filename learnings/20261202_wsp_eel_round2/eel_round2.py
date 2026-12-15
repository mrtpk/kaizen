"""Weight-Space Programming - the eel detector, round 2: the checks and the numbers of the post.

Part A runs three tools of the study on small synthetic arrays (NumPy only):
  1. the protected closed-form edit of one class row (keeps the mean background logit, lifts small eels by delta)
  2. why a task vector scaled past 1 can break a model: batch-norm running variances go negative
  3. why val() and predict() see different inputs: the letterbox arithmetic of Ultralytics
Part B prints the study's results from study_results.json (exported from the detection dumps and the
private labels by tools/export_blog_numbers.py in the study repository), and the numbers that only the agent's
reports give (REPORT_NUMBERS, each with its source file and section in the study repository).

Every number in the post comes from this script.
Run:  uv run --with numpy python eel_round2.py
"""

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


# Numbers of the post that come from the agent's reports, not from the detection dumps (study repository paths).
REPORT_NUMBERS = [
    ("median length of a missed eel / a found eel, px (round 10, val() harness)", "42 / 106",
     "experiment-journal.md, round 10a 'what limits detection'; REPORT.md 3c"),
    ("separate eel passes in set A; 95 % noise of a box mAP difference", "27; +-0.010", "REPORT.md 3, finding 1"),
    ("checkpoints in the all-checkpoint sweep of set A", "160", "REPORT.md 3a"),
    ("epochs of each fine-tune of the task vector", "50", "REPORT.md 3a"),
    ("cosine of the task vectors of two seeds", "0.61", "experiment-journal.md, round 10a layer-group edits"),
    ("eel-erased empty training frames; synthetic edge-slot negatives", "564; 1,128",
     "experiment-journal.md, round 11 step 1 and round 12"),
    ("small eels for the head edit: long side, px; background sample of eel frames", "<= 80; 5 %",
     "WRITEUP.md 3, step 5"),
    ("tiny eels in the activation readout: long side, px", "<= 40", "REPORT.md 3e"),
    ("extra eels at twice the head-edit strength", "1 to 3", "REPORT.md 3f, round 15b"),
    ("slot channels zeroed in the suppression test", "5", "REPORT.md 8, round 16b"),
    ("IR-ODWSP: models; mean AP gain; best small-object AP gain", "17; +0.06; +0.31", "REPORT.md 9"),
]


def load() -> dict:
    return json.loads((HERE / "study_results.json").read_text())


# ---- 1. protected closed-form edit -----------------------------------------
def protected_edit(P: np.ndarray, N: np.ndarray, w: np.ndarray, b: float, delta: float,
                   whiten: bool = True) -> tuple[np.ndarray, float]:
    """Edit one class row (w, b) of a 1x1 conv.

    P: features at small-eel anchors, N: features at background anchors (rows = anchors).
    d = (Cov_N + lam I)^-1 (mu_P - mu_N); w' = w + beta d; b' = b - beta d.mu_N.
    beta is set so the mean logit gain on P is delta. The mean logit on N does not change.
    """
    mu_p, mu_n = P.mean(0), N.mean(0)
    diff = mu_p - mu_n
    if whiten:
        cov = np.cov(N, rowvar=False)
        lam = 1e-3 * np.trace(cov) / cov.shape[0]
        d = np.linalg.solve(cov + lam * np.eye(cov.shape[0]), diff)
    else:
        d = diff
    beta = delta / float(d @ diff)
    return w + beta * d, b - beta * float(d @ mu_n)


def toy_features(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """64 channels. Background has two loud nuisance channels (wall texture, light); small eels differ from
    background a little in many quiet channels and a lot in one loud one."""
    dim = 64
    scale = np.ones(dim)
    scale[:2] = 6.0  # loud background channels
    N = rng.normal(size=(200_000, dim)) * scale
    shift = np.full(dim, 0.15)
    shift[0] = 2.0  # the eels also move a loud channel
    P = rng.normal(size=(2_000, dim)) * scale + shift
    return P, N


def edit_check() -> dict:
    rng = np.random.default_rng(0)
    P, N = toy_features(rng)
    w: np.ndarray = np.asarray(rng.normal(size=P.shape[1])) * 0.05
    b = -6.0
    out = {}
    for name, whiten in (("whitened", True), ("plain", False)):
        w2, b2 = protected_edit(P, N, w, b, delta=1.0, whiten=whiten)
        gp = (P @ w2 + b2) - (P @ w + b)
        gn = (N @ w2 + b2) - (N @ w + b)
        out[name] = {"gain_P_mean": float(gp.mean()), "gain_N_mean": float(gn.mean()),
                     "gain_N_q9999": float(np.quantile(gn, 0.9999))}
    return out


# ---- 2. scaled task vectors and batch-norm variances -------------------------
def bn_check() -> tuple[float, float, float]:
    """prod + k * (var_a - var_b) on one BN running variance; returns the value at k = 1, 1.5, 2."""
    prod, var_a, var_b = 0.020, 0.014, 0.026  # child a (copy-paste) shrank it, child b (control) grew it
    tau = var_a - var_b
    return prod + 1.0 * tau, prod + 1.5 * tau, prod + 2.0 * tau


# ---- 3. letterbox arithmetic -------------------------------------------------
def letterbox(w0: int = 640, h0: int = 360, imgsz: int = 512, stride: int = 32) -> dict:
    r = imgsz / max(w0, h0)
    w, h = round(w0 * r), round(h0 * r)
    # predict(): rect letterbox to the next multiple of the stride
    pw, ph = math.ceil(w / stride) * stride, math.ceil(h / stride) * stride
    # val() with rect batches: shape = ceil(size / stride + pad) * stride, pad = 0.5
    vw, vh = math.ceil(w / stride + 0.5) * stride, math.ceil(h / stride + 0.5) * stride
    return {"resized": (w, h), "predict": (pw, ph), "val": (vw, vh), "val_pad_side": ((vw - w) // 2, (vh - h) // 2)}


def fmt(c: dict) -> str:
    return "  ".join(f"@{k} {v[0]}/{v[1]}" for k, v in c.items())


def main() -> None:
    d = load()
    print("== Part A: the tools on synthetic arrays")
    e = edit_check()
    wh, pl = e["whitened"], e["plain"]
    print(f"1. Protected edit, delta 1: mean gain small eels {wh['gain_P_mean']:.3f}, "
          f"mean gain background {wh['gain_N_mean']:.1e}")
    print("   Mean gain on small eels is delta. Is pass?", abs(wh["gain_P_mean"] - 1) < 1e-9)
    print("   Mean background logit unchanged. Is pass?", abs(wh["gain_N_mean"]) < 1e-9)
    print(f"   Top 0.01 % background gain: whitened {wh['gain_N_q9999']:.2f}, plain mean difference "
          f"{pl['gain_N_q9999']:.2f}")
    print("   Whitening protects the background tail better. Is pass?", wh["gain_N_q9999"] < pl["gain_N_q9999"])
    print("   Top background gain stays below delta. Is pass?", wh["gain_N_q9999"] < 1.0, "  # False on purpose")
    k1, k15, k2 = bn_check()
    print(f"2. BN running variance prod + k * tau: k=1 {k1:.3f}, k=1.5 {k15:.3f}, k=2 {k2:.3f}")
    print("   k = 1 keeps it positive. Is pass?", k1 > 0)
    print("   k = 2 keeps it positive. Is pass?", k2 > 0, "  # False on purpose: the model breaks")
    lb = letterbox()
    print(f"3. 640x360 at imgsz 512: resized {lb['resized']}, predict() input {lb['predict']}, "
          f"val() input {lb['val']}, grey per side {lb['val_pad_side']}")
    print("   val() pads 16 px on every side. Is pass?", lb["val_pad_side"] == (16, 16))

    print("\n== Part B: the study")
    print("numbers from the agent's reports:")
    for what, value, src in REPORT_NUMBERS:
        print(f"  {what}: {value}   [{src}]")
    for s in ("set_A", "set_B", "set_B_new"):
        print(s, d[s])
    print("weight files scored on set A, at least:", d["n_weights_scored_on_A_lower_bound"])
    A, B = d["A_e2e"], d["B_e2e"]
    steps = [("prod", "weights__eel_weights_20261107"),
             ("1-2 task vector + bias", "r10__ckpt__b_s1_1_0_0"),
             ("3 fine-tune, blend 0.5", "r10__ckpt__i_F2_0.5"),
             ("4 long run, epoch 100, blend 0.5", "r12__ckpt__N300_100_0.5"),
             ("5a head edit stride 8", "r15__ckpt__o2_n3_2"),
             ("5b + stride 16 = pick", "r15__ckpt__o2_n3s16_1")]
    print("deployed mode, eels / false-alarm frames (set A of 445 eels; set B-new of 586 eels):")
    for name, t in steps:
        b_new = fmt(B[t]["B_new"]) if t in B else "not scored"
        print(f"  {name:34s} A {fmt(A[t]['A'])}   B-new {b_new}")
    p, k = B["weights__eel_weights_20261107"], B["r15__ckpt__o2_n3s16_1"]
    n = d["set_B_new"]["eels"]
    print(f"B-new recall @0.25: prod {p['B_new']['0.25'][0] / n:.1%}, pick {k['B_new']['0.25'][0] / n:.1%}; "
          f"all of set B @0.25: prod {p['B']['0.25']}, pick {k['B']['0.25']}")
    print("B-new @0.25, the top models:", sorted(((v["B_new"]["0.25"][0], t) for t, v in B.items()), reverse=True)[:5])
    print("head edit gain on set A @0.25 (base -> edited, eels):")
    pairs = [("r12__ckpt__N300_100_0.5", "r15__ckpt__o2_n3s16_1"), ("r12__ckpt__N300_100_0.5", "r15__ckpt__o_n3s16_1"),
             ("r11__ckpt__L300_50_0.5", "r15__ckpt__o_l3s16_1"), ("r13__ckpt__blend600", "r15__ckpt__o_b6s16_1"),
             ("r11__ckpt__fw1s16_1", "r15__ckpt__o_fws16_1"), ("r12__ckpt__N300_150_0.5", "r16__ckpt__o2_n150s16_1"),
             ("r11__ckpt__L300_100_0.25", "r16__ckpt__o2_l100qs16_1"),
             ("r12__ckpt__N300_50_0.25", "r16__ckpt__o2_n50qs16_1")]
    for base, ed in pairs:
        gb, ge = A[base]["A"]["0.25"], A[ed]["A"]["0.25"]
        line = f"  {ed:28s} +{ge[0] - gb[0]:2d}  (fp {gb[1]} -> {ge[1]})"
        if base in B and ed in B:
            line += f"   B-new +{B[ed]['B_new']['0.25'][0] - B[base]['B_new']['0.25'][0]}"
        print(line)
    hs = d["head_edit_stats"]
    print("o2o eel logit before the edit, on the fit anchors (P small eels, N background):")
    for name in ("o2_n3", "o2_n3s16"):
        s = hs[name]
        print(f"  {name}: " + ", ".join(f"{k} {v:.2f}" for k, v in s.items() if isinstance(v, float)))
    print("head edit gains on the fit anchors (mean on small eels; background percentiles and max):")
    for name in ("o_n3_1", "o2_n3_2", "o2_n3s16_1"):
        g = d["head_edit_gains"][name]
        print(f"  {name:11s} P mean {g['gain_P_mean']:.2f}  N q99.9 {g['gain_N_q999']:.2f}  "
              f"N q99.99 {g['gain_N_q9999']:.2f}  N max {g['gain_N_max']:.2f}")
    V = d["A_val_o2m"]
    print("random-edit control, val() + NMS head, set A, eels / FP frames @0.25 (start S = b_s1_1_0_0):")
    for t in ("r10__ckpt__b_s1_1_0_0", "r10__ckpt__i_F2_0.5", "r11__ckpt__rand_g0", "r11__ckpt__rand_g1",
              "r11__ckpt__rand_shuf"):
        print(f"  {t:24s} {V[t]['A']['0.25']}")
    print("blend factor, set A @0.05 / @0.10 / @0.25, val() + NMS head | deployed:")
    for t in ("r10__ckpt__i_F2_0.5", "r10__ckpt__i_F2_0.6", "r10__ckpt__i_F2_0.75", "r10__runs__F2__last"):
        print(f"  {t:24s} {fmt(V[t]['A'])} | {fmt(A[t]['A'])}")
    print("the scoring trap, raw 600-epoch model on set A @0.25 (eels / FP frames):")
    t = "r11__runs__L600__last"
    print(f"  val() + NMS head {d['A_val_o2m'][t]['A']['0.25']}, predict() + NMS head "
          f"{d['A_o2m_predict'][t]['A']['0.25']}, deployed {A[t]['A']['0.25']}")
    t = "r11__ckpt__fw1s16_1"
    print(f"  fw1s16_1 (NMS-head edits): val() + NMS head {d['A_val_o2m'][t]['A']['0.25']}, predict() + NMS head "
          f"{d['A_o2m_predict'][t]['A']['0.25']}, deployed {A[t]['A']['0.25']}; "
          f"its base i_F2_0.5 deployed {A['r10__ckpt__i_F2_0.5']['A']['0.25']}")
    print("what failed (deployed mode, set A, @0.10 and @0.25):")
    for t in ("r10__runs__F2__last", "r11__ckpt__H2", "r11__runs__L300__last", "r11__runs__L600__last",
              "r12__runs__N300__last", "r10__ckpt__i_F2_0.75", "r11__ckpt__rand_g0", "r9__ckpt__cpd_all",
              "r16__ckpt__sup_l600_0"):
        if t in A:
            print(f"  {t:28s} @0.10 {A[t]['A']['0.10']}  @0.25 {A[t]['A']['0.25']}")
    act = d["activations"]
    print("activations (eel logit, max over scales; share above conf 0.25), groups", act["groups_n"])
    for m in ("prod", "fw1s16_1", "L600raw"):
        r = act["by_model"][m]
        print(f"  {m:9s} " + "  ".join(f"{g} {v['median']:.2f} ({v['share_above']:.0%})" for g, v in r.items()))
    wd = d["wdelta"]
    print("relative weight change vs prod (dw), backbone low / o2o class head:")
    for k in wd:
        if any(x in k for x in ("o2_n3s16_1", "blend600", "L600", "rand_g0", "cpd_all", "i_F2_0.5")):
            print(f"  {k:24s} bblo {wd[k]['bblo']['dw']:.2f}  cls_o2o {wd[k]['cls_o2o']['dw']:.2f}")


if __name__ == "__main__":
    main()
