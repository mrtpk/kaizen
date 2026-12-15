# LinkedIn post: Weight-Space Programming - The eel detector, round 2

**Attach (carousel, in order):** `resources/fig1_recipe.png`, `resources/fig2_head_edit.png`, `resources/fig3_scoring_trap.png`

---

A deployed eel detector now finds a third of the eels it missed, on 10,970 frames that no model was chosen on, with no new false alarm. A weight edit gave the last part of that gain, not most of it.

The model is a small YOLO detector that counts eels in infrared video at a fish pass. At its working threshold it found 494 of 586 eels on the new frames. The final model finds 526, with the same single false-alarm frame. Same size, same speed, same inference code.

Claude Code (Opus 5.5) ran every experiment on one GPU. I set the goals and the rules.

The largest step was plain: fine-tune the model, then keep only half of the change. The training frames all contain an eel, so a fine-tune learns to fire on empty water. Blending it back at half strength removed that and kept most of the gain.

The last step is a closed-form edit of one row of the detection head. It raises the eel score on small eels and keeps the mean background score where it was. It added 7 to 13 eels on every model it was tried on.

The trap: for most of the project the agent scored the model in a different way than it runs. Ultralytics val() pads each frame with 16 px of grey; predict() does not. With the same weights and the same head, one model flagged 3,378 empty frames under val() and 141 under predict().

Part 4 of my weight-space programming series.

#WeightSpaceProgramming #ComputerVision #ObjectDetection

---

**First comment:** https://www.thomaspaul.dev/2026/12/202612weight-space-programming-eel-detector-round-2.html
