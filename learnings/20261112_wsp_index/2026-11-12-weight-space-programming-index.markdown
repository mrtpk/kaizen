---
layout: post
title:  "Weight-Space Programming - Index: the experiments and the lessons"
date:   2026-11-12 00:00:00 +0530
categories: deep-learning
mathjax: true
---

Each experiment in this series edits the weights of a real model, and this page ties them together. It lists every experiment, its post and its code, and the lessons that hold across them. I add a row for each new experiment.

## Before diving in, what is weight-space programming?
Weight-space programming means changing a trained network by reading and writing its weights directly, from an understanding of what each part computes, mostly instead of training it with gradient descent. Two exceptions in these notes: an interpolation after a fine-tune in the first experiment, and in the fourth, fine-tunes blended back into the model before a closed-form edit. The fourth post says how much of its gain each step gave. The term comes from [Sparks of Weight-Space Programming][mit] by Takehi, Teoh, Zhang and Khattab at MIT CSAIL. In their headline result, an LLM edited 131,072 weights of Qwen3.5-0.8B to remove a looping bug, and MATH-500 rose from 7.9 % to 48.1 %.

My question in every experiment is the same: can I understand a model from its weights, and can I fix a real error with an edit that I can explain?

In every experiment, a coding agent wrote and ran the code. I set the goal and the rules, and I read the results. Each post names the agent.

## The experiments

| # | Post | Model and task | Agent | Hardware | Result | Code |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | [Editing an eel detector without new data][eel] | YOLO26n-seg, 3.06M parameters, eels in infrared video | Claude Code | CPU only | held-out fitness 1.3346 to 1.4004, recall 0.894 to 0.944; most of the gain from a rule that changes no weight | [wsp-yolo-eel][repo-eel] (no checkpoint, frames or labels; crop figures only) |
| 2 | [Teaching Qwen3.5-0.8B when to call a tool][qwen] | Qwen3.5-0.8B on BFCL-V4 tool use | Cursor (v1), Claude (v2) | one RTX 5090 | +0.66 to +2.61 overall; two edits, each better in one mode only | [wsp-qwen-tools][repo-qwen]; v7 model on [Hugging Face][hf-qwen] |
| 3 | [Can an agent quantize an LLM better than a recipe?][quant] | Llama-3-8B and Qwen3-32B, quantization without gradient training | Claude Code (Opus 5.5) | AMD MI325X | Qwen3-32B passes +4 % perplexity at 3.74 bits per weight; a greedy KL allocation ties it, so the agent's allocation claim is withdrawn | [wsp-llm-quant][repo-quant] (code and lab notes; no result files) |
| 4 | [The eel detector, round 2: fine-tunes, blends and a closed-form head edit][eel2] | the deployed YOLO26n-seg eel detector of row 1, NMS-free head; hybrid: fine-tunes, blends back, closed-form head edit | Claude Code (Opus 5.5) | one GPU | on 10,970 frames no model was chosen on: 494 to 526 of 586 eels at conf 0.25, same single false alarm; a blend back gives the largest step, the head edit +13 | [wsp-yolo-eel-round2][repo-eel2] (all code, summary results and logs; no checkpoint, frames or labels) |

Side notes are short notes next to the experiments. They use only gradient training, so they are not weight-space programming experiments, and they have no row in the table and no repository of their own.

- [Side note: an agent drives the training of the eel detector][side-eel]: Claude Code (Opus 5.5) ran a 5-fold training study of the eel detector on one AMD MI325X GPU and read the weights of the runs. Averages of independent runs collapse; averages of children of one trunk are safe but not better. The candidate was never compared against the production model. Its files are now in the [wsp-yolo-eel-round2][repo-eel2] repository as round 01 (`cv/HANDOFF.md`, `cv/fold*`, `cv/final`, `cv/wsa`).

The repositories hold the code, the logs and the reports. The eel checkpoints, frames and labels are not public, so the first and the fourth study do not run from their repositories as they are. The second one runs from the public base model up to a full BFCL run (levels 1 to 4 of its README); the edit cells need new forward passes on a GPU. The third has no result files.

## What held across the experiments

### Reading the weights works
The weights gave fast, correct first guesses. In the eel detector, the class biases showed 21 dead classes and a dead detection scale before any frame ran. In Qwen, in non-thinking mode, a linear read at the input of the last MLP knew better than the model itself when to call a tool. Exact surgery was safe: cutting the eel head from 22 classes to 1 changed no metric.

### An edit did not add what the model lacks
In both models, the errors that remained after the edits were not in one editable place. The missed eels were short or cut off, and the best linear read on their features did not separate them. Qwen's remaining failures were wrong argument values, multi-turn state and memory. No edit changed those. Two small models do not prove a general limit, but in both cases the fix probably needs new data, a new input or a larger model, not an edit. The fourth experiment agrees: its fine-tunes and edits lifted the score of eels of 40 px or less towards the threshold, and still no model fired on them reliably.

### An edit of one decision moves along a trade-off
The eel row edit traded recall against false positives: each eel that it won back cost 11 to 29 false positives. The Qwen edits traded false calls against correct calls. In thinking mode, every edit that raised irrelevance lost AST. An edit can find a better point on the trade-off. None removed it. In the fourth experiment, a closed-form edit of the deployed head added 7 to 13 eels at conf 0.25 on each of seven bases with no new false alarm at that threshold: a better point. At twice the strength it added 1 to 3 more eels and new false alarms: the trade-off was still there.

### The biggest wins were not where I looked first
In the eel study, most false positives were second boxes on eels that were already found. A local-maximum rule in the head removed them, with nothing to fit, and gave most of the gain. In Qwen, the ten-line ceiling calculation of the score formula was the most useful result, and it came last.

### In-sample numbers were too optimistic
The first two studies have no blind test. The eel settings were chosen on the half that I score. The first Qwen edit was fitted on the benchmark itself, and the benchmark chose the second one from four candidates. The fourth study has one: 10,970 frames that arrived after its model was fixed, scored once. Its gain held there, although at least 309 weight files had been scored on its other test set.

### A cheap control is the test of a claim
In the quantization study, the agent measured Qwen3-32B and found real facts: one linear makes almost all of the 3-bit weight damage, another one creates the massive activation, and FP8 activations are almost free. In these rounds, its per-layer bit allocation did not beat a greedy allocation from per-linear KL, at equal bits. More rounds follow, with a better experiment design. The control took 4.6 GPU-hours of measurement and a few lines of code. Without it, the agent's main claim would have stood. In the fourth experiment, the control was a random edit of the same size as the real one: it found fewer eels than the start, and the real edit found more. So the direction of the edit mattered, not its size.

### Score the way you deploy
Until round 14 of the fourth experiment, the agent scored with Ultralytics `val()` and the NMS head. The model runs with `predict()` and the NMS-free head. `val()` adds 16 px of grey padding on every side, so edge objects scored very differently: with the same weights and the same NMS head, one model flagged 3,378 empty frames under `val()` and 141 under `predict()`. Edits of the NMS head were invisible in deployment.

### A blend back repairs a fine-tune whose data lacks negatives
The eel training frames all contain an eel, so every fine-tune learned to fire on empty frames. A blend that keeps half of the fine-tune removed that and kept most of the gain. On new footage it was the largest single step of the fourth experiment.

## Do these before the first edit
This list comes from the first two studies; step 9 comes from the fourth. Each step can stop a project early, and an early stop is cheaper than a failed edit.

1. **Calculate the ceiling of the goal.** Use the metric formula and a census of the base model's errors. For each part of the metric, take its weight times the share of its failures that the edit can fix. If the sum is below the goal, change the goal or the method.
2. **Make the evaluation split first.** Split by time, recording or data source, not by random rows: neighbouring video frames and rows from one dataset leak. Keep a third split for the final test.
3. **Check the data setup.** Folder names, train/val/test lists, label classes, training logs. The eel training list held every frame, so no held-out data existed.
4. **Look at 20 or more failures by eye.** Many "missed short eels" were cut off or almost invisible, and the labels may be at fault (not checked). The Qwen "text" rows meant something else than I assumed.
5. **Count every error type**, not only the one you expect.
6. **Cross-tabulate the label against the data source.** When one source gives all positives and another all negatives, a read learns the source.
7. **Measure the probe ceiling on held-out data.** If the best linear read at a site cannot separate the cases, no linear edit at that site can fix them.
8. **Tune the regularization before you report a negative result.** With too little ridge, no Qwen read beat the model. With more, they did.
9. **Score the way the model is deployed.** The same call, the same head and the same input geometry, from the first round.

## What worked, and what did not

| Failure type | Can an edit fix it? | Seen in |
| --- | --- | --- |
| A decision that a linear read at one site separates well | yes, with a trade-off | Qwen: call or text |
| A dead or unused part | yes, exactly | eel: 21 dead classes, a dead scale |
| A missing post-processing step | yes, often with no new weights | eel: duplicate boxes |
| Two good parts that the model does not combine | yes, with an exact closed-form merge | eel: the two heads, merged by widening |
| Missing information in the input or the features | not in these studies | eel: short and cut-off eels |
| A resolution limit of the architecture | not in these studies | eel: masks from a 1/4-resolution grid |
| A capability limit | not in these studies | Qwen: argument values, multi-step state, memory |
| A fine-tune that fires on background its data never shows | yes, blend it back at α ≤ 0.5 | eel round 2: empty frames |
| Small objects that the deployed head scores just below background | yes, with a protected closed-form edit at small strength | eel round 2: small eels, +7 to +13 per base |

Techniques that worked: reading biases and output rows, exact surgery with an exact check, an output merge by widening, a parameter-free rule in the graph, interpolation after a fine-tune, a rank-1 edit of the last MLP, programming a single neuron with a ridge gate, a blend back of a fine-tune at α 0.5, and a protected closed-form edit of one class row.

Techniques that failed: weight averages of networks that do not share a basis (the side note shows why: the activations shrink, and on one fold a shared trunk prevents it), threshold shifts on scores that the features cannot separate, "no call" targets taken from refusal rows, a push at the decision token when the reasoning already planned the action, and post-processing that the errors make useless. From the fourth experiment: a task vector scaled past 1 (batch-norm variances go negative), repeated fine-tune and blend cycles (the drift compounds), a raw 300-epoch fine-tune with synthetic negatives of a shape seen in the test errors, zeroing the channels behind false alarms (the alarms moved), and any edit of a head that is not deployed.

## How I evaluate an edit now
1. Count both sides of the trade-off before I accept an edit.
2. Accept a gain only when every seed of the edit is above every seed of the base, and use four or more seeds. With no real effect, the rule passes by chance once in 6 tries with 2 seeds against 2, once in 20 with 3 against 3, and once in 70 with 4 against 4. The fourth experiment broke this rule: one or two seeds per step. Its check on new footage carries its claim.
3. Do not choose between candidates on the final test. If I must, report the result as optimistic. In the fourth experiment every choice used set A, and only the new frames were blind.
4. Measure the side effects, the speed and the memory, together with the accuracy.
5. Write every evaluation as one line in one log, and make every table from that log.

## What comes next
More experiments follow. Each one gets a post, a wsp- repository, and a row in the table above. A side note gets a post and a line under the table.

So, in short: weights are a good place to read a model and a safe place for exact surgery, and an edit of one decision buys a better point on a trade-off, not a new capability. The cheapest step in the first two studies was the one I did last: the ceiling of the goal.

**Reference:**
+ [Sparks of Weight-Space Programming (Takehi, Teoh, Zhang and Khattab, MIT CSAIL)][mit]
+ [Weight-Space Programming - Editing an eel detector without new data][eel]
+ [Weight-Space Programming - Teaching Qwen3.5-0.8B when to call a tool][qwen]
+ [Weight-Space Programming - Side note: an agent drives the training of the eel detector][side-eel]
+ [Weight-Space Programming - Can an agent quantize an LLM better than a recipe?][quant]
+ [Weight-Space Programming - The eel detector, round 2: fine-tunes, blends and a closed-form head edit][eel2]
+ [wsp-yolo-eel][repo-eel], [wsp-qwen-tools][repo-qwen], [wsp-llm-quant][repo-quant], [wsp-yolo-eel-round2][repo-eel2]

[mit]: https://rikiyat.github.io/blog/weight-space-programming
[eel]: https://www.thomaspaul.dev/2026/11/202611weight-space-programming-an-eel-detector.html
[qwen]: https://www.thomaspaul.dev/2026/11/202611weight-space-programming-qwen-tool-calls.html
[repo-eel]: https://github.com/mrtpk/wsp-yolo-eel
[repo-qwen]: https://github.com/mrtpk/wsp-qwen-tools
[side-eel]: https://www.thomaspaul.dev/2026/11/202611weight-space-programming-side-note-agent-drives-training.html
[hf-qwen]: https://huggingface.co/mrtpk/Qwen3.5-0.8B-wsp-tool-use
[quant]: https://www.thomaspaul.dev/2026/11/202611weight-space-programming-llm-quantization.html
[repo-quant]: https://github.com/mrtpk/wsp-llm-quant
[eel2]: https://www.thomaspaul.dev/2026/12/202612weight-space-programming-eel-detector-round-2.html
[repo-eel2]: https://github.com/mrtpk/wsp-yolo-eel-round2
