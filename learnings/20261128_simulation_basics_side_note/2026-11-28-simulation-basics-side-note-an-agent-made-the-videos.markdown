---
layout: post
title:  "Simulation Basics - Side note: a coding agent made the videos"
date:   2026-11-28 00:00:00 +0530
categories: simulation
mathjax: true
---

Can a coding agent make 28 narrated explainer videos from 28 Python scripts? It did: the videos in [part 1][part1], [part 2][part2] and [part 3][part3] of this series are its work. It also failed at one job: a vertical version for Reels and Shorts. And the video kit as a whole was an experiment: it did not pass my own quality gate, and I will rework it in a later round. This note is a short side step about what held, what failed, and what I would tell the agent at the start next time.

The agent was Claude Code (CLI) with Opus 5.5. It wrote the narration scripts, the video kit, every scene and every check, and ran the voice, render and sound jobs. I set the goals and the rules, approved the scripts before any voice was generated, and judged the results. The kit and the session record are not public; the facts about the process in this note come from the agent's own written record, and the facts about the videos come from a script that measures the published files.

## How is a lesson video made?
Each video is an HTML page rendered frame by frame with [HyperFrames][hyperframes]. The scenes are HTML and SVG, animated with GSAP on a paused timeline, so every render is identical. The voice is a cloned text-to-speech voice. Whisper gives the time of each spoken word, and the captions and on-screen events are placed on those times.

![Two panels. 1: what one video starts from: a spec that re-runs the lesson script and asserts every narrated number, then the voice with Whisper word times and a 97 % word-match gate, then the HyperFrames project with scenes and captions on the word times. 2: what stops a wrong video: checks (hyperframes check, and the 16:9 build must equal a saved baseline), then the render at 1920x1080 and 30 fps, then the master, measured at -15.3 to -14.6 LUFS with a true peak at or below -1 dBTP.](https://raw.githubusercontent.com/mrtpk/kaizen/master/learnings/20261128_simulation_basics_side_note/resources/fig1_video_pipeline.png)
*Figure: the pipeline for one lesson video. The gates fail the build; they do not warn.*

## What held?
Rules that a script can check held every time.

**Every narrated number is asserted.** For 26 of the 28 lessons, a spec runs the lesson script as a subprocess, re-computes the numbers the narration says, and asserts that both agree. The two pilot videos (lessons 6 and 9) came first; a data script re-runs their models and asserts their numbers. A video cannot say a number that the model does not produce.

**The voice must match the script.** Whisper transcribes each take, and a take with less than 97 % word match against the script is generated again.

**A change for one format must not touch the other.** After every engine change, every 16:9 build had to be identical to a saved baseline. This gate is the reason the 16:9 videos survived the vertical work below. Two engine edits did change the 16:9 output; the gate caught one, and the other was found by reading the code. So the gate has to run after every edit, not only at the end.

**The sound is measured.** Let's look at the published files. The script below measures all of them:

{% highlight python %}
print(f"length: {min(durs):.0f} s to {max(durs):.0f} s, total {sum(durs) / 60:.1f} min")
# ... (count, size, frames and loudness are printed the same way)
print("All 28 lessons have a video. Is pass?", len(rows) == 28)
print("No true peak above -1 dBTP. Is pass?", max(r[7] for r in rows) <= -1.0)
# videos: 28
# length: 59 s to 97 s, total 35.0 min
# size: 130 MB, largest 8.8 MB
# frames: ['1920x1080 at 30/1']
# loudness: -15.3 to -14.6 LUFS, highest true peak -2.6 dBTP
# All 28 lessons have a video. Is pass? True
# Every video is 1920x1080. Is pass? True
# No true peak above -1 dBTP. Is pass? True
{% endhighlight %}

The full script is available [here][script].

## What failed?
Taste that no script can check. I asked for vertical 9:16 versions of the same videos, for Reels and Shorts, in the same font, colours and style. The agent made four versions, and I rejected all of them.

![Four 9:16 frames of lesson 3 at the same moment, side by side. v1: small boxes in a narrow column near the top, the question under them, subtitles near the middle and an empty lower half. v2: larger boxes, still stacked from the top, subtitles near the middle. v3: the same stack moved down, subtitles near the bottom. v4: larger text and boxes, the group centred a little above the middle, subtitles near the bottom.](https://raw.githubusercontent.com/mrtpk/kaizen/master/learnings/20261128_simulation_basics_side_note/resources/shot1_vertical_versions.png)
*Figure: the same moment of lesson 3 in the four vertical versions, v1 to v4 from left to right.*

| Version | Layout | My verdict |
| --- | --- | --- |
| v1 | the 16:9 scene squeezed into a column: small charts, stacked note lines, an empty lower third | rejected in one blunt word |
| v2 | a fixed stack from the top, subtitles near the middle | "contents are cramped in top. the subtitle should be at the bottom but it is in the middle" |
| v3 | the same stack, centred, subtitles at the bottom | "your layout is way off" |
| v4 | blocks centred at every moment, a new block pushes the group up, full-width charts, large numbers | I stopped the work |

Why did it fail? The agent's own record names five design causes. I agree with them:

1. **Converted, not designed.** Every version started from the 16:9 scene and moved its parts. A vertical video needs its own composition: one large focus element in the middle, and few things at once.
2. **Reserved space.** Versions 2 and 3 reserved the final layout of a scene from its first frame. Early frames showed a lone title above a large hole.
3. **The platform safe zone became the design brief.** The Reels and Shorts buttons cover the bottom of the frame, so the agent pushed all content into the top two thirds. I wanted the whole frame used, and accepted the overlap.
4. **Small focus elements.** Charts used about half the width, and the payoff numbers became small note lines.
5. **Two alignment axes.** Left-aligned content and centred subtitles made the frame look off-centre.

The process failed too, and that cost more than the design:

- **Batch before sample.** Version 1 went to all 26 lessons of the kit and 15 episode parts before I had approved one sample. All of those renders were deleted.
- **The principle came late.** The rule that worked, "use the centre space for the content, and move the elements to the top when the focus changes", came from me, after three rejected versions.
- **Estimates in human hours.** The agent first said 3 to 4 hours, then passed on a reviewer's 9 to 11 hours without a check. Its measured pace was about 15 minutes per lesson.
- **"Running" without a check.** Commands went into a terminal window that was busy with a preview server, and the status said they were running.

## What would I tell the agent next time?
These rules are now in the agent's memory for this project:

1. For a new visual format, state the design principle in one sentence and agree on it before any code.
2. Make one or two samples. Get approval. Only then convert the batch.
3. Estimate from the pace measured in the same session, and check any number a reviewer gives.
4. After starting a background job, confirm that the process exists, and watch every job for failure, not only for success.
5. Run the regression gate after every engine edit.

So, in short: the agent was reliable where a rule could be checked by a script, such as numbers, word match, regression and loudness. It was unreliable where the check was my eye, and the fix is in the process: one sample, one sentence of design intent, and my approval before the batch.

**Reference:**
+ [Simulation Basics - Part 1: Loops, agents and emergence][part1]
+ [Simulation Basics - Part 2: Game AI, engines and the LLM decision slot][part2]
+ [Simulation Basics - Part 3: Queues, checks, equations and chaos][part3]
+ [HyperFrames][hyperframes]

[part1]: https://www.thomaspaul.dev/2026/11/202611simulation-basics-1-loops-agents-and-emergence.html
[part2]: https://www.thomaspaul.dev/2026/11/202611simulation-basics-2-game-ai-engines-and-the-decision-slot.html
[part3]: https://www.thomaspaul.dev/2026/11/202611simulation-basics-3-queues-checks-equations-and-chaos.html
[script]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261128_simulation_basics_side_note/video_facts.py
[hyperframes]: https://github.com/heygen-com/hyperframes
