---
layout: post
title:  "Weight-Space Programming - The eel detector, round 2: fine-tunes, blends and a closed-form head edit"
date:   2026-12-02 00:00:00 +0530
categories: deep-learning computer-vision
mathjax: true
---

The production eel detector of my [first note][eel] misses about one eel in six at its working threshold. This note is about a second round on the same model: a coding agent combined short fine-tunes, blends back into the starting weights, and a closed-form edit of one row of the detection head. On 10,970 frames that no model was chosen on, the final model finds 526 of 586 eels at conf 0.25, against 494 for production, with the same single false-alarm frame. Recall goes from 84.3 % to 89.8 %. The model has the same size, speed and inference code as production.

The short answer to "did weight-space programming do it?" is: partly. A fine-tune blended back into the model gives the largest step. The closed-form head edit gives the last 13 eels. The first two edits of the recipe do something I cannot explain.

The agent was Claude Code (CLI) with Opus 5.5, on one GPU in Docker, for six days. It wrote and ran every experiment and kept a journal. I set the goals and the rules, approved each change to them, and supplied a second test set at the end. The plans, the journal, the reports, every script, every summary result and every log are in [wsp-yolo-eel-round2][repo]. The checkpoints, the frames and the labels are not public, as in the first note. The [index][index] lists all the notes of this series.

## Before diving in, why is this a hybrid?
Weight-space programming means changing a trained network by reading and writing its weights directly, from an understanding of what each part computes. In this round, most steps are not that. Two of them are gradient fine-tunes, and the step that matters most is a weight blend after a fine-tune. Only the last step is an edit that I can write as a formula. I keep the note in the series as experiment 4, and I say for each step how much it gave, so you can judge the share of each part.

Let's look at the setup.

| Item | Detail |
| --- | --- |
| Model | YOLO26n-seg, imgsz 512, 22 classes, eel = class 21; production weights of note 1 |
| Deployment | Ultralytics `predict()`, the NMS-free one-to-one head |
| Training frames | 4,986 infrared frames, 640 x 360; every frame contains an eel |
| Set A | 9,469 frames: 445 eels in 426 frames, 9,043 empty frames; used for every choice |
| Set B-new | 10,970 frames of a later labelled release: 586 eels, 10,384 empty; scored once, at the end |
| Count | an eel is found when a detection at or above the threshold has box IoU ≥ 0.5 with it; a false alarm is an empty frame with any eel detection |

Two facts shape everything below. **No training frame is empty**, while 95 % of the test frames are. And YOLO26 has **two class heads**: a one-to-many head that needs NMS, and a one-to-one head that does not. Production runs the second.

## Rounds 02 to 08: a gate that nothing passed
The first plan had a strict gate: a new model replaces production only if, in one scoring of set A, it beats production on mask mAP50-95, mask mAP50, box mAP50-95 and eel frames found, with at most one false-alarm frame. Over seven rounds the agent tried new recipes from COCO weights, background crops, fine-tunes of production, frozen-backbone heads, mask-only training, re-ranking heads and linear probes. No checkpoint passed.

The post-mortem in the repository names the reasons, and I agree with them. The agent screened production's children on fold-0 frames, and production had trained on those frames. That screen passed over the one checkpoint that later beat production on every line of set A, as the best of 160 checkpoints scored there; part of that gain may be luck. The gate asked for a precision that set A does not have: its 426 eel frames come from only 27 eel passes, so a box mAP difference has a 95 % noise of about ±0.010. And there was too much process and too few runs aimed at a better model.

In round 10 I changed the goal. Masks were dropped; the goal became more eels found, without more false alarms. Everything below uses that goal. **The final model's mask and box mAP in deployed mode were not measured.**

## What limits detection?
Before diving into the recipe, let's look at what production gets wrong on set A. The agent kept every detection and sorted the errors.

- **The misses are tiny eels.** The median length of a missed eel is 42 px, against 106 px for a found one (round 10, `val()` harness of the section "The scoring trap").
- **The "false positives" are pass edges.** Every top false alarm of every model sits in a frame just before or after a labelled pass: an eel half in view at the image edge, left unlabelled.

It means that the target is the score of small eels, not empty background. The head logits say the same, even after the fine-tunes of steps 3 and 4 below. In the step-4 model, the one-to-one head at stride 8 gives small training eels a mean eel logit of −9.72, while the top 0.01 % of background anchors reach −7.71. The head scores small eels below its strongest background.

## The recipe, and what each step gave
The final model is built in five steps from the production weights. The table gives the deployed-mode counts after each step. These are sequential deltas, not an ablation.

| Step | What it does | Set A @0.10 | Set A @0.25 | Set B-new @0.10 | Set B-new @0.25 |
| --- | --- | --- | --- | --- | --- |
| start | production | 390 / 1 | 369 / 1 | 516 / 1 | 494 / 1 |
| 1-2 | copy-paste task vector, then +1.0 on the stride-8 eel bias | 0 / 0 | 0 / 0 | not scored | not scored |
| 3 | 30-epoch fine-tune, blended back at α 0.5 | 405 / 3 | 388 / 1 | 533 / 1 | 519 / 1 |
| 4 | 300-epoch fine-tune with empty frames, epoch-100 snapshot blended back at 0.5 | 403 / 1 | 392 / 1 | 532 / 1 | 513 / 1 |
| 5a | protected head edit, stride 8, δ 2 | 407 / 1 | 399 / 1 | not scored | not scored |
| 5b | the same edit at stride 16, δ 1: **final** | 407 / 1 | 403 / 1 | 538 / 1 | 526 / 1 |

*Eels found / false-alarm frames. Set A has 445 eels, set B-new 586.*

![Two panels. 1: one bar per step from production to the final model, eels found on set B-new at conf 0.25: production 494, steps 1-2 not measurable (no detections in deployed mode), step 3 519, step 4 513, step 5 526. 2: bars of eels found on set B-new at conf 0.05, 0.10 and 0.25 for production (523, 516, 494) and the final model (541, 538, 526), each with 1 false-alarm frame.](https://raw.githubusercontent.com/mrtpk/kaizen/master/learnings/20261202_wsp_eel_round2/resources/fig1_recipe.png)
*Figure: the recipe and the gain of each step on the frames no model was chosen on.*

**Steps 1 and 2: a task vector that silences the deployed head.** The agent fine-tuned production twice on the same frames for 50 epochs: once plainly, and once with empty background crops and copy-paste augmentation. The difference of the two runs cancels the drift of extra training and keeps what the crops and copy-paste teach. Added to production, it was the best model of round 09 under the NMS head, and two seeds agree (cosine 0.61). A stride-8 bias edit then lifted small-eel scores. But in deployed mode, these models produce **no detection at any threshold**: their one-to-one head is silent. Step 3 brings it back. I do not know why, and no "production, then fine-tune, then blend" control was scored. So the share of the task vector in the final gain is unknown.

**Step 3: fine-tune, then blend back.** A raw 30-epoch fine-tune finds more eels but fires on empty frames: the training data never shows an empty frame, so the fine-tune learns that every frame has an eel. In deployed mode it flags 192 empty frames at conf 0.10 (3,139 under the `val()` harness of the section "The scoring trap"). Blending keeps half of the change:

$$\theta = \theta_{start} + \alpha (\theta_{fine-tune} - \theta_{start}), \quad \alpha = 0.5$$

At α 0.5 the deployed model flags 3 empty frames at conf 0.10 and 1 at 0.25. At α 0.75 the alarms start to come back (41 at conf 0.05, against 5 at α 0.5). This is WiSE-FT, and on set B-new it is the largest single step: +25 eels at conf 0.25.

A random edit of the same size is the control. Under the NMS head, Gaussian noise with the per-tensor norm of the real edit, or the real edit shuffled within each tensor, finds 360 to 382 eels at conf 0.25 from a start of 383; the real edit finds 394. The direction of the edit matters, not its size.

**Step 4: a long fine-tune, blended back early.** The agent made 564 empty training frames by erasing the eel from real frames with the median background of each pass, and added 1,128 synthetic "edge slot" negatives. It then fine-tuned for 300 epochs and blended the epoch-100 snapshot back at 0.5. On set A this cleaned up low-threshold false alarms. On set B-new it **lost** 6 eels at conf 0.25. And a disclosure: the agent designed the synthetic slots after it looked at false-alarm crops of set A. No test pixels were used, but the final model carries test-informed data for no measured gain.

**Step 5: a protected closed-form edit of the deployed head.** This is the weight-space programming step, and the next section explains it. On set B-new it adds 13 eels at conf 0.25, with no new false alarm.

## The protected head edit
Let's say the eel row of the last 1x1 conv of the one-to-one head is $w$ with bias $b$, and $x$ is the feature vector at one anchor. From training frames only, collect two sets of features: $P$ at anchors inside small eels (long side ≤ 80 px), and $N$ at background anchors (the eel-erased empty frames plus a 5 % sample outside eels). Then:

$$d = (\Sigma_N + \lambda I)^{-1} (\mu_P - \mu_N), \qquad w' = w + \beta d, \qquad b' = b - \beta\, d^\top \mu_N$$

with $\lambda = 10^{-3}\, \mathrm{tr}(\Sigma_N) / \dim$ and $\beta$ chosen so that the mean logit gain on $P$ is $\delta$. The bias term makes the mean background logit exactly unchanged. Whitening by $\Sigma_N$ points the edit away from channels in which background varies a lot. No gradients, one pass over the training frames. The form comes from the protected readout edit of [FWSP][fwsp].

Let's look at the code. The check runs the edit on synthetic features: 64 channels, two of them loud for background, and small eels that differ a little in many quiet channels and a lot in one loud one.

{% highlight python %}
def protected_edit(P, N, w, b, delta, whiten=True):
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

# 1. Protected edit, delta 1: mean gain small eels 1.000, mean gain background 1.9e-16
#    Mean gain on small eels is delta. Is pass? True
#    Mean background logit unchanged. Is pass? True
#    Top 0.01 % background gain: whitened 2.97, plain mean difference 8.50
#    Whitening protects the background tail better. Is pass? True
#    Top background gain stays below delta. Is pass? False   # False on purpose
{% endhighlight %}

The last line is the limit of the method. The protection holds for the mean of the background, not for its tail: a few background anchors gain more than the eels. The real edit shows the same: at stride 8 and δ 2, the top 0.01 % of background anchors gain 3.13, more than the eels' 2.0. That is why the strength must stay small. The final model uses δ 2 at stride 8 and δ 1 at stride 16; stronger variants added false alarms.

![Two panels. 1: eels gained at conf 0.25 by the head edit on seven bases of set A: +11, +9, +10, +13, +13, +7 and +9, with the false-alarm count at 0.25 unchanged at 1 on every base; on set B-new, +13 and +8 on the two bases that were scored there. 2: the logit gain of the stride-8 edit at δ 2 on its fit anchors: +2.00 on small eels on average, against +1.90, +3.13 and +4.97 at the 99.9th percentile, the 99.99th percentile and the maximum of background anchors.](https://raw.githubusercontent.com/mrtpk/kaizen/master/learnings/20261202_wsp_eel_round2/resources/fig2_head_edit.png)
*Figure: the head edit adds eels on every base it was tried on, and its protection holds for the mean, not for the tail.*

The edit works on every base the agent tried: +7 to +13 eels at conf 0.25 on seven bases of set A, with the false-alarm count unchanged. Doubling its strength adds 1 to 3 more eels and starts to add false alarms. So the edit does not remove the trade-off between found eels and false alarms; it finds a better point on it, and the point stops moving at about δ 2.

What it does not do: it does not create a response that the network lacks. The agent read the eel logit inside each missed eel. Production barely responds to the 7 eels of 40 px or less (median logit −8.51). A model of round 11, with the fine-tune and blend of step 3 and the same edits on the NMS head, lifts them to −2.08. The raw 600-epoch fine-tune, with no edit, lifts them to −1.31. Neither fine-tuning nor editing made these eels reliable: at most 43 % of them score above the threshold.

## The scoring trap
Until round 14 the agent scored with Ultralytics `val()` and the one-to-many head with NMS. Production runs `predict()` and the one-to-one head. I did not check that the two match. They do not, in two ways.

**The input is different.** `val()` with rectangular batches letterboxes each frame into a canvas with grey padding; `predict()` does not.

{% highlight python %}
def letterbox(w0=640, h0=360, imgsz=512, stride=32):
    r = imgsz / max(w0, h0)
    w, h = round(w0 * r), round(h0 * r)
    pw, ph = math.ceil(w / stride) * stride, math.ceil(h / stride) * stride              # predict()
    vw, vh = math.ceil(w / stride + 0.5) * stride, math.ceil(h / stride + 0.5) * stride  # val(), pad 0.5
    ...
# 3. 640x360 at imgsz 512: resized (512, 288), predict() input (512, 288), val() input (544, 320), grey per side (16, 16)
#    val() pads 16 px on every side. Is pass? True
{% endhighlight %}

Objects at the image edge, where the half-visible eels and the dark slot of the tube end are, score very differently with 16 px of grey next to them. **The head is different.** Edits of the one-to-many head are invisible to the one-to-one head.

![Two panels. 1: false-alarm frames at conf 0.25 of the raw 600-epoch fine-tune on set A: 3,378 under val() with the NMS head, 141 under predict() with the NMS head, 106 in deployed mode. 2: a model with edits on the NMS head only: 405 eels with 4 false-alarm frames at conf 0.25 when scored with the NMS head, 388 with 1 in deployed mode, the same as its unedited base.](https://raw.githubusercontent.com/mrtpk/kaizen/master/learnings/20261202_wsp_eel_round2/resources/fig3_scoring_trap.png)
*Figure: the same weights under three scorings. The deployed one is the only one that counts.*

The agent found it in round 14, because its activation readouts did not match its scores. It re-scored all models in deployed mode and redid the head edit on the one-to-one head; the gains over production shrank, and the picks changed. This is a pitfall of the framework, not a research result. But it decided which models looked good for most of the project.

## The final check
Set B-new arrived after the final model was fixed: 10,970 new frames, no frame shared with training or with set A (checked by image hash). It was scored once.

| Model | conf 0.05 | conf 0.10 | conf 0.25 |
| --- | --- | --- | --- |
| production | 523 / 1 | 516 / 1 | 494 / 1 |
| final model | 541 / 1 | 538 / 1 | 526 / 1 |

The gain is +22 eels at conf 0.10 and +32 at conf 0.25, with the same false-alarm frame for both models. That frame is one frame away from a labelled eel: most likely an unlabelled eel at a pass edge. The four best models on set B-new are within 4 eels of each other (526, 525, 524, 522), so the top is a tie. The gain over production is not.

## What did not work
Deployed mode on set A, eels found / false-alarm frames at conf 0.10 and 0.25, unless noted.

| Attempt | Result | Why it failed |
| --- | --- | --- |
| Task vector scaled by 1.5 or 2 | broken models | batch-norm running variances can go negative; clamping them did not rescue all cases |
| Raw 30-epoch fine-tune | 402 / 192, 389 / 22 | no empty training frame: it fires on empty frames |
| Blend at α 0.75 | 41 false-alarm frames at conf 0.05 (α 0.5: 5) | the blend keeps too much of the fine-tune |
| Fine-tune, blend, repeat | 405 / 35, 387 / 1 after two cycles | each cycle adds false alarms; the loop was stopped |
| 600 epochs, raw | 400 / 489, 394 / 106 | longer training sharpens the false alarms too |
| Synthetic edge-slot negatives, 300 epochs, raw | 397 / 263, 394 / 36 | learned the painted slots, not the real one |
| Zeroing the 5 channels behind the slot alarms of the 600-epoch model | 402 / 397, 392 / 186 (before: 400 / 489, 394 / 106) | the false alarms move to other channels |
| Head edits on the one-to-many head | 388 / 1 at 0.25, same as the base | the deployed head never sees them |

The toy check shows one way a scaled task vector can fail. A task vector also moves the batch-norm running variances, and a difference of two variances can be negative. In the study the cause was not found for every broken model, because clamping the variances did not repair all of them.

{% highlight python %}
# 2. BN running variance prod + k * tau: k=1 0.008, k=1.5 0.002, k=2 -0.004
#    k = 1 keeps it positive. Is pass? True
#    k = 2 keeps it positive. Is pass? False   # False on purpose: the model breaks
{% endhighlight %}

The weights also say why the blend is needed. The step-3 model moves the low backbone 19 % from production and the one-to-one class head 7 %. The raw 600-epoch fine-tune moves them 57 % and 77 %: it leaves production's basin. And the failed all-frames task vector and the random control moved the backbone as much as the winners did (19 % and 18 %). Size does not predict a good edit.

## What is new here, and what is not
Most parts are known. [IR-ODWSP][irodwsp] edits YOLO26 detection heads in closed form, with covariance preconditioning, and treats the one-to-one head as the deployed head; it reports a mean +0.06 AP over 17 models on COCO, up to +0.31 AP on small objects. [WiSE-OD][wiseod] blends fine-tuned detectors back at 0.5. Task vectors are [task arithmetic][taskarith]. The head edit here is a simpler single-class, per-scale variant in the same family as IR-ODWSP and [FWSP][fwsp]. What I did not find in the literature is the combination: fine-tunes, blends and a closed-form edit of the deployed head, on a production model, checked on footage that no choice used. The closest negative result is [Salem][salem]: weight edits of YOLO26 guided by an LLM, CMA-ES or random search did not transfer beyond the frames they were scored on. Here the gain held on footage that no choice used. It is one camera site, so the numbers do not compare with COCO results.

## Limits
- One camera site and one labelling process. Set B-new is unseen by every choice, but it comes from the same site.
- At least 309 weight files were scored on set A, and every choice used it. Only the final model was checked on set B-new.
- The synthetic negatives of step 4 were designed after viewing test false alarms.
- Masks were dropped in round 10. The final model's mask and box quality in deployed mode are not measured.
- The silent one-to-one head after steps 1-2 is not understood.
- Each step has one or two seeds.

## What I take from it
- A blend back into the starting weights is the cheapest repair of a fine-tune whose data lacks negatives. In this study it gave the largest gain.
- A closed-form edit of one row gave a consistent gain on every base, with no new false alarms at the working threshold. It moved the model along the trade-off, and the move stops at a small δ.
- An edit did not add what the model lacks: the tiny eels.
- Score the way you deploy: the same call, the same head, the same input geometry, from the first round.

So, in short: on a deployed detector, a fine-tune blended back at half strength and a closed-form edit of the deployed head found a third of the missed eels on new footage, with no new false alarm; the weight edit gave the last part of the gain, not most of it.

The script with every number of this note is available [here][script].

**Reference:**
- [Sparks of Weight-Space Programming][mit], Takehi, Teoh, Zhang and Khattab, MIT CSAIL.
- [Weight-Space Programming - Editing an eel detector without new data][eel]
- [Weight-Space Programming - Side note: an agent drives the training of the eel detector][side-eel]
- [Weight-Space Programming - Index][index]
- [IR-ODWSP: Reparameterizing Your Object Detectors for Weight Space Programming][irodwsp], C.-Y. Wang.
- [FWSP: Do We Really Need an LLM for Weight-Space Programming?][fwsp], L. Yao.
- [Can Large Language Models Optimize Pretrained Neural Network Weights?][salem], M. A. Salem.
- [WiSE-OD: Benchmarking Robustness in Infrared Object Detection][wiseod], Medeiros et al.
- [WiSE-FT: Robust fine-tuning of zero-shot models][wiseft], Wortsman et al.
- [Editing Models with Task Arithmetic][taskarith], Ilharco et al.
- [wsp-yolo-eel-round2][repo]

[mit]: https://rikiyat.github.io/blog/weight-space-programming
[eel]: https://www.thomaspaul.dev/2026/11/202611weight-space-programming-an-eel-detector.html
[side-eel]: https://www.thomaspaul.dev/2026/11/202611weight-space-programming-side-note-agent-drives-training.html
[index]: https://www.thomaspaul.dev/2026/11/202611weight-space-programming-index.html
[irodwsp]: https://arxiv.org/abs/2611.29882
[fwsp]: https://arxiv.org/abs/2611.34612
[salem]: https://arxiv.org/abs/2611.17789
[wiseod]: https://arxiv.org/abs/2507.18925
[wiseft]: https://arxiv.org/abs/2109.01903
[taskarith]: https://arxiv.org/abs/2212.04089
[repo]: https://github.com/mrtpk/wsp-yolo-eel-round2
[script]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261202_wsp_eel_round2/eel_round2.py
