---
layout: post
title:  "Two daily channels - 2000 Instagram posts made with a coding agent"
date:   2026-12-06 00:00:00 +0530
categories: generative-ai agents
mathjax: false
---

Can one person and a coding agent make 1000 days of Instagram posts, and then post them with nobody watching? I did it twice. [@verses.selah][vs] posts one short Bible-verse Reel a day; it started on 2026-11-06 and had posted 30 days by 2026-12-05. [@the.little.sunlight][ls] posts one carousel of small, warm thoughts a day; it started on 2026-12-05. Each channel has 1000 posts ready. This note is about how they were made: the experiments that chose the look, the content at scale, the images at scale, and the publisher that runs alone. It is also about what failed.

The agent was Claude Code (CLI) with Opus 5.5. It ran the experiments, wrote the code, ran the image and music jobs, and wrote the reports. Sonnet agents wrote content in parallel batches, and separate Opus and Fable agents reviewed plans, content and reports. I set the goals and the limits, made the brand decisions, and approved each stage before the next one. The code, the records and the session logs of both channels are not public. The facts about the process in this note come from those records. Every number comes from a snapshot of them, taken on 2026-12-06, which the script next to this note prints and checks. The script is available [here][script].

**Contents**

1. Summary of results
2. What are the two channels?
3. How did the agent and I split the work?
4. @verses.selah: how did the experiments choose the look?
5. @verses.selah: how were 1000 different days made?
6. @the.little.sunlight: what changed when we did it again?
7. @the.little.sunlight: what did 1000 days take?
8. How does a post go out with nobody watching?
9. What else failed?
10. What would I tell the agent at the start next time?

## Summary

- **Two channels, one process.** Both channels follow the same steps: test the options wide and cheap, lock a spec, write one content file for all 1000 days, make pictures without text, set the text in code, check every post against the content file, and post one a day from a small cloud server.
- **The experiments are most of the value.** @verses.selah needed a model testbed and three style rounds to lock its look. @the.little.sunlight used the same process and locked its look after one unattended night of 25 sample days.
- **Measurement beats taste only when the measurement is right.** The agent's first noise metric for the music measured rumble below 20 Hz that nobody hears. I kept hearing noise, and my complaint started the re-measurement. A metric weighted like the ear agreed with my ear.
- **The agent's own scores were weak evidence.** Its style scores did not separate five styles (means 4.58 to 4.67 of 5). An independent reviewer agent did separate them, and found defects the agent had missed.
- **Brand decisions belong to the owner.** On @the.little.sunlight, I changed or rejected six of the agent's picks: the starting look, the text card, the fonts, the font pairing, the mascot name and the handle.
- **The publisher fails safe.** It halts before the first API call on any mismatch, and it never posts a day twice. On @verses.selah it halted twice on its second day, for two different reasons, and posted nothing wrong.

## What are the two channels?

| | @verses.selah | @the.little.sunlight |
|---|---|---|
| post | Reel, 1080x1920, 15 s | carousel of 3 to 5 slides, 1080x1350 |
| text | one Bible verse (World English Bible, word for word) | original writing: a hook, 1 to 3 small pictures, a takeaway |
| picture | one watercolour still with a slow camera push | one clay-diorama image per slide |
| text on the picture | the verse on a frosted-glass card | handwriting (Caveat) set directly on the picture |
| sound | an instrumental music bed per verse | none |
| mascot | none | Lumi, "the little sunlight", on about 1 day in 2 |
| days ready | 1000 | 1000 (3928 slides) |

![Three slides of a published carousel. Slide 1: a snowy street of brick row houses at dusk, with the text "Someone next door gets home late tonight." Slide 2: a cleared snowy path with a shovel leaning by a gate, with the text "Their walk is clear down to the stones. Your shovel leans by the gate." Slide 3: the clay mascot in a yellow raincoat, seen from behind, next to the shovel at the gate, with the text "They will walk in on clear ground and never know it was you."](https://raw.githubusercontent.com/mrtpk/kaizen/master/learnings/20261206_two_daily_channels/resources/shot4_ls_day1_published.jpg)
*Figure: day 1 of @the.little.sunlight, as published. The caption starts with one plain sentence: "The kindest help is the kind nobody sees."*

Both channels use the same pipeline. Figure 1 shows it.

![Three panels. 1: what is fixed before any picture is made: a content file with one entry per day (text, scene, seed, caption), then checks (word rules, similarity, a validation block and hashes), then approval (I approve the samples, reviewer agents read the rest). 2: how the pictures are made: images in batches with one model load and no text in the picture, then contact sheets where images are checked by eye and bad ones made again, then compose, where text, font and handle are set in code (a Reel also gets music and a slow push). 3: how a post reaches Instagram: a post package (slides or video, caption, and for carousels a sha256 per file), then a cloud folder with zips of finished posts that the server fetches, then the publisher, which posts one per UTC day and halts on any mismatch.](https://raw.githubusercontent.com/mrtpk/kaizen/master/learnings/20261206_two_daily_channels/resources/fig1_pipeline.png)
*Figure: the pipeline that both channels share. Nothing is generated at post time; the publisher only reads files.*

Two choices in this pipeline did most of the work:

1. **Pictures never contain text.** The image model draws the scene. Code sets the text, the font and the handle afterwards. A late change to any of them costs minutes of CPU, not hours of image generation. When I changed the handle of @the.little.sunlight after the sample run, all 25 sample days were composed again in minutes.
2. **One content file is the record.** Each channel has one JSON file with all 1000 days: the text, the scene, the seed, the caption and the schedule. Code checks it and stamps a validation block on it. Nobody edits it by hand. The publisher compares each post with this file before it posts.

## How did the agent and I split the work?

The agent did the work; I made the decisions. In practice, each stage ended with a short report and a choice for me:

| stage | the agent | me |
|---|---|---|
| experiments | plans, runs, contact sheets, findings with one pick per question | the pick, often not the agent's |
| content | the schedule, parallel writer agents, the validator, fixes | the rules, the samples, "good enough" |
| images | bulk jobs, contact sheets, re-renders | spot checks |
| publishing | the publisher, the tests, the server setup scripts | the Instagram token, the server, the go-live |

Two kinds of review ran through all of it:

- **A plan review before each stage.** A separate Opus agent read each plan before the work started. On @the.little.sunlight, the first plan for the sample run changed style, text treatment, subject and slide count all at once. The review turned it into a paired test: the same posts in every style, so the style is the only variable.
- **An independent reviewer during and after.** A second agent scored samples and checked reports. It found a face on a clay figure that the agent had called faceless, an unreadable handle, stock phrases, and 4 wrong statements in the final pitch.

## @verses.selah: how did the experiments choose the look?

The goal was 1000 Reels from 1000 verses. Before any of the 1000 was made, the agent tested the options in four steps (Figure 2). Each step was wide and cheap first, and narrow later.

![Three panels with tables of question, kept, dropped and why. 1: the testbed and round 1 chose a still image with a slow push over generated video, ACE-Step for music, HiDream and FLUX.3 for images, a full-bleed watercolour style, and one motif per verse. 2: round 2 chose a card behind the text, HiDream first, and a type size cap of 190 px. 3: round 3 chose a frosted card at 37 % with a 26 px blur, spectral subtraction against noise, and a measured number of audio steps](https://raw.githubusercontent.com/mrtpk/kaizen/master/learnings/20261206_two_daily_channels/resources/fig2_verses_selah_rounds.png)
*Figure: the testbed and three style rounds of @verses.selah. Each row is one decision, with the reason it was made.*

### The testbed: video or a still?

The first question was the format. The agent tested 10 open models (4 video, 3 image, 3 audio). The open video models are trained on clips of about 5 s, and longer clips need stitching. A Reel of a verse needs 15 s or more of calm. So the answer was a still image with a slow camera push, plus a generated music bed. Image and music models are cheap and they hold their quality.

### Round 1: everything, wide

Round 1 made 140 backgrounds (5 styles on 20 verses with the models in rotation, plus 4 verses on all three models), 21 music beds from 3 music models, and 74 test videos, with 0 errors. I chose from contact sheets: one page per verse with every model and style side by side.

![A contact sheet with 3 rows (the image models Qwen-Image, HiDream and FLUX.3) and 5 columns (the styles watercolor, watercolor bleed, cinematic, painterly and minimal), all for the same verse and motif, "soft dawn after rain". The plain watercolor style leaves white paper margins; the cinematic style has a small person in the field.](https://raw.githubusercontent.com/mrtpk/kaizen/master/learnings/20261206_two_daily_channels/resources/shot1_vs_round1_model_style.jpg)
*Figure: one round 1 contact sheet: one verse, three image models, five styles. I chose the full-bleed watercolour.*

Round 1 found three things that a quick test would have missed:

- **A music model that ignores the length.** MiniMax Music 3 returned beds from 9.8 s to 32 s for a 32 s request. It was dropped.
- **Watercolour as a sheet of paper.** All three models read "lots of untouched white paper" as a sheet of paper inside the frame, with a white margin. A prompt for a wash from edge to edge reduced it, but 19 of 56 watercolour images still had a margin, so the compositor now crops a flat margin automatically.
- **Exact duplicate images.** The first verse list had only 65 distinct visual motifs for 1000 verses, and 155 motif-theme pairs; one pair came 73 times. With a fixed seed, two verses with the same motif gave byte-identical images. The first fix was a seed per day plus small scene variations chosen by code. The real fix came later: a new dataset with its own motif for every verse (next section).

### Round 2: the length ladder

The text box must work for every verse, not only for the first 20. Round 2 tested layouts on a ladder of 5 verses from 21 to 173 characters: the shortest, the median and the longest of all 1000. The first 20 verses only spanned 31 to 148. Text with no backing failed at both ends. The ladder also found two bugs: a long book name ran past the text box, and the type size was capped at 126 px, so short verses stopped growing. The cap went up to 190 px.

The agent also corrected itself in this round: it had said that FLUX left white paper margins, but its own measurement showed 10 of 25 HiDream images with a margin and 0 of 25 FLUX images. The report said so.

### Round 3: the card and the noise

Rounds 1 and 2 drew the card as a flat tint over the picture. That is not frosted glass. Round 3 added a real blur behind the card and compared both at five opacities.

![Two rows of five frames of the same verse, "Pray without ceasing.", on a window with bare branches behind the text. The top row (frosted, with the backdrop blurred) is clean even at 24 %. The bottom row (flat tint, as in rounds 1 and 2) shows the branches through the text, faintly even at 78 %.](https://raw.githubusercontent.com/mrtpk/kaizen/master/learnings/20261206_two_daily_channels/resources/shot2_vs_round3_frosted_vs_flat.jpg)
*Figure: frosted against flat, at 24 % to 78 % opacity, on the busiest background.*

With a flat tint, the only way to hide the branches is about 78 % opacity, and then the picture is gone. With the blur, even 24 % is clean. The opacity becomes a matter of taste, not legibility. I chose 37 % (the agent had suggested 51 %); the blur is 26 px.

The music had a harder problem. At full volume I heard a low noise in the ACE-Step beds. In round 2 the agent measured the noise floor and found ACE-Step the cleaner model, so it reported that it could not confirm the noise. In round 3 it swept the number of denoising steps on the same 7 beds. I listened, chose 50 steps, and then said that 1000 steps sounded worse and that every bed still had noise. The first metric gave a strange curve: the floor fell up to 500 steps and then jumped back at 1000 (Figure 3).

![Three line charts over denoising steps 10, 25, 50, 100, 300, 500 and 1000. 1: the unweighted noise floor falls from -59.0 to -63.7 dBFS at 500 steps and jumps back to -59.4 dBFS at 1000. 2: the A-weighted noise floor falls steadily from -75.4 to -81.4 dBA, lowest at 1000. 3: the share of energy above 12 kHz stays between 0.87 % and 1.04 % up to 500 steps, then jumps to 2.26 % at 1000.](https://raw.githubusercontent.com/mrtpk/kaizen/master/learnings/20261206_two_daily_channels/resources/fig3_noise_metric.png)
*Figure: the same step sweep seen by three measures. Only the third matches what I heard.*

The cause: about 98 % of the energy in the first metric sat below 20 Hz. It was rumble from the decoder, and nobody can hear it. Weighted like the ear (A-weighting), the floor keeps falling, and 1000 steps is the quietest of all. But 1000 steps still sounded worse to me. The third measure explained it: the energy above 12 kHz more than doubled, which is bright artefacts that no floor metric sees. The script checks these three readings of the sweep:

{% highlight python %}
by = {r["steps"]: r for r in sweep}
print("Unweighted floor at 1000 steps is worse than at 500. Is pass?",
      by[1000]["floor_dbfs"] > by[500]["floor_dbfs"])                      # True
print("A-weighted floor at 1000 steps is the lowest. Is pass?",
      by[1000]["floor_dba"] == min(r["floor_dba"] for r in sweep))         # True
print("Energy above 12 kHz at 1000 steps is more than twice that at 300. Is pass?",
      by[1000]["hf_pct"] > 2 * by[300]["hf_pct"])                          # True
{% endhighlight %}

Two more lessons came out of this round:

- **A filter cannot remove noise that sits under the music.** The noise was flat from 100 Hz to 5 kHz. A low-pass filter at 12 kHz gained +0.01 dBA. Spectral subtraction (a noise profile taken from the quiet frames and subtracted everywhere) gained +13.5 dBA and left the music level within 0.04 dB.
- **The step count did not carry over to production.** Round 3 recommended 300 steps. Production later used 8 steps with the scheduler setting that the turbo checkpoint needs (shift 3.0), which is the range the checkpoint was distilled for. A bed now takes under a second.

The round ended with one locked spec file: every value, the measurement behind it, and a table of rejected options with the reason for each. The values went into one spec file that production reads. Nobody discusses the choices again unless a new test says so.

## @verses.selah: how were 1000 different days made?

The duplicate-image finding of round 1 changed the dataset. The rule became: **each verse gets its own scene and its own music, written by hand from that verse's words.** No templates, no word lists, and no code that writes prompt text.

1. **A schedule first.** Code gave each day a season (250 days each), one of 12 music families, and a subject type, so that neighbouring days look and sound different.
2. **Parallel writers.** Sonnet agents wrote the visual motif and the music motif for a batch of 100 verses each, in parallel, from a written brief.
3. **Lint and fixes.** Code checked lengths, repeats and the schedule. The agent fixed what it flagged.

The result: 1000 distinct visual motifs and 1000 distinct music motifs, every clip 15 s. The captions came from the same approach: a short plain message per verse, 1 to 2 emojis, and 5 hashtags. An LLM pass chose the emojis, and a review changed 439 of the emoji pairs.

## @the.little.sunlight: what changed when we did it again?

For the second channel I asked the agent to study the @verses.selah records and follow the same process, not to build a general system from it. The experiment phase took one night instead of three rounds, because the method was known. Three things went differently.

**1. Content came before the look.** The agent started with the image server and its timing. I stopped it: content first. The agent then proposed 7 content rules, each with one pick and a reason: original writing, no quotes of famous people, the voice of a kind friend in the second person, no "should", no religion, ordinary-life subjects, and a fixed carousel shape (a hook of 8 words or fewer, 1 to 3 small pictures, a takeaway of 15 words or fewer). I accepted them before the sample run.

**2. The sample run was mostly unattended.** In the first 40 minutes I made four corrections (no reused style, no card, no reused fonts, handwriting). Then the agent ran the rest of the sample alone: 25 days and 98 slides in 5 h 34 min, five styles, at most 3 attempts per day, a log of every generation, and a reviewer agent at the midpoint. All 25 days passed on the first attempt; 4 single slides were made again.

![Five versions of the same first slide, "The morning doesn't ask you to be ready.", each with a small house on a misty hill: B gouache, C film photo, D chalk pastel, E risograph and F clay. All five have a similar pale palette and a similar layout.](https://raw.githubusercontent.com/mrtpk/kaizen/master/learnings/20261206_two_daily_channels/resources/shot3_ls_one_post_five_styles.jpg)
*Figure: one post of the sample run in five styles. The shared seed gives a shared layout; the pale palette makes them look alike.*

The figure shows two lessons at once. The chalk and risograph styles did not come out as asked: the model has no chalk texture and no risograph grain. And the palette set the mood more than the style words did. On a pale palette every style looked beige. The second half of the run used one saturated accent colour per post (sunflower yellow, coral, sky blue), and the posts read as joyful.

**3. The defect became the brand.** The clay style kept adding small clay figures by itself, sometimes with faces. Instead of fighting it, the agent proposed a fixed character: a small clay figure in a sunflower-yellow raincoat, always seen from behind. The image model did not hold the character from words alone (the hood became a bob of brown hair between slides). A test with a reference image held it, and production uses that reference model for every mascot slide.

Figure 4 shows the result of the run, and who made which decision.

![Three panels. 1: the sample run: three posts in five styles, with the agent's mean scores (B gouache 4.67, C film photo 4.67, D chalk pastel 4.67 failed, E risograph 4.62 failed, F clay diorama 4.58 chosen as the most distinct look). 2: brand decisions, the agent's pick against my choice: the verses.selah watercolour against a new look; the frosted card against text on the picture; the verses.selah fonts against handwriting fonts; Pacifico plus Patrick Hand against Caveat on all slides; Pip against Lumi, the little sunlight; @little.sunlight against @the.little.sunlight. 3: production: 3928 raw images from bulk jobs with 0 failed; 128 made again after the contact sheets, 77 fixed by a new seed and 51 by a pick from 4 candidates.](https://raw.githubusercontent.com/mrtpk/kaizen/master/learnings/20261206_two_daily_channels/resources/fig4_little_sunlight.png)
*Figure: the sample run, the brand decisions and production of @the.little.sunlight.*

The agent's style scores were nearly flat: 4.58 to 4.67 out of 5. The clay style, which I chose, had the lowest mean. The reviewer scored lower and wrote the useful sentence: the posts were too beige to read as joyful. The scores did not choose the style; the pictures did.

The text needed its own experiment, because there is no card. Code finds the calmest horizontal band of each picture and sets the text there, with the ink colour taken from that band and a soft halo; the placement changed four times during the run, each time because of a real slide, and line breaks follow the phrase, not the width.

For the font, the agent ran 9 fonts on real slides during the run, and then 6 pairings on one finished post. Its pick was Pacifico with Patrick Hand. I chose Caveat on all slides: one hand, like a note from a friend. Music was also tested (35 clips from 3 models), and I parked it: the carousels carry no music.

## @the.little.sunlight: what did 1000 days take?

**Ideas before posts.** The agent first wrote an idea bank: 1000 one-line angles, one per day, each different from the others. The idea bank was reviewed before any post was written. This kept 1000 days from collapsing into 50 ideas told 20 times.

**A validator for the voice.** The content rules became code: word limits per slide role, banned words ("should", "must", "need to", "have to", religious words, hustle words), forced turns, US words and spelling, caps on sameness across all days, and a similarity check between days. The validator caught each break of these rules, in every batch. Two Sonnet writers wrote 100 days each per cycle; Opus and Fable agents reviewed them. When the review found flat posts, the plan was a further rewrite pass. I cut it: "good fun positive vibes ... we dont need perfection". The agent fixed only 52 posts with clear defects.

**Images in bulk.** During the second channel, the self-hosted image server got a bulk mode: one job with thousands of items and one model load. The 3928 slides of @the.little.sunlight came out of bulk jobs with 0 failed items. The sample run had shown the cost of the old way: a median of 183 s per image. In a timing test, the denoising took 22 s of 253 s; the rest was loading the model again for every image.

**Every image checked.** The prompt for production said what must not be in the picture, in positive words ("seen from a distance, wide open sky above", "a plain warm wall filling the upper half"). The stray clay figures were gone: on 4 test slides that had shown figures, the new prompt with the same seeds showed none. Contact sheets of all 1000 days still found 128 bad images. A new seed fixed 77. For the other 51, the agent made 4 candidates each and picked the best. Tiny distant figures were accepted where every candidate had one.

**A caption fix after the build.** All 1000 posts were built when a reader close to me found them too subtle: you had to work out the point. The fix did not touch the slides. The first caption line is now one plain sentence that says the point, at most 100 characters, followed by 1 to 3 emojis from a list of 322 allowed ones. The question and the hashtags stayed. The new lines live in a separate overlay file, so a later rebuild of the content keeps them. An independent agent checked all 1000 lines before they went in.

## How does a post go out with nobody watching?

Both channels post from a small cloud server, with the same publisher (Figure 5). It runs once a day at a random time. It does not generate anything and does not call an LLM. It reads files, checks them, posts, records the post, and commits the record to git.

![Two panels with tables. 1: what must be true before Instagram gets a call: lock (no other run is active, else exit with no change); halt file (no earlier failure is open, else skip until a person clears it); git pull (the record is current and clean, else halt before the post); post check (files and checksums match the content file, else halt before the post); git preflight (a commit and a push will work, else halt before the post); in-flight (an interrupted run is finished first: record it, do not post twice). 2: what happens during the post: stage (files go to a short-lived URL, removed after the run); publish (media containers, then publish; asks again if the reply is lost); record (day, media id, time, file hash; commit and push the record).](https://raw.githubusercontent.com/mrtpk/kaizen/master/learnings/20261206_two_daily_channels/resources/fig5_publish_run.png)
*Figure: the gates of one publish run. Every failure path stops before Instagram gets a call, or makes sure that a post is recorded once.*

The rule behind it: **a failure may cost days, never a double post.** After any failure, the job writes a halt file, and every later run refuses to start until a person has looked. A marker on disk tracks an interrupted run. When a run finds the marker, it first asks Instagram whether the earlier post went out, and records it if so. The token is sent only in a request header, never in a URL, and every log handler removes it.

These rails were not in the first version. An independent review of the publisher, before it went live, found a risk of double posts and weak handling of the token. The rails came from that review. Then the first two days on @verses.selah tested them:

| what happened | effect | change |
|---|---|---|
| Day 1 posted with a black cover: the first frame of the fade-in. | fixed by hand in the app | the cover is now the frame at 2 s |
| A commit from another machine reached GitHub; the server had not pulled it. | the run halted before the post | the job now pulls before each post |
| Meta blocked the app's API access for a while, with no stated reason. | the run halted before it created anything | none; after access came back, the next run posted |

In each case, nothing was posted twice and nothing was left half done.

@the.little.sunlight added one more gate. Each post has a `post.json` with the caption, the alt texts, the sha256 of every slide and the sha256 of its day in the content file. Before each post, the publisher compares all of it. When the caption overlay changed after the build, a push of the new content file without the new post files would have halted the run. The two had to go to the server together, and they did: day 1 went out with the new caption.

## What else failed?

Most failures are in the sections above: the noise metric, the self-scores, the reused look. These are the rest:

- **The start date was two days early.** The content file says that day 1 is 2026-12-07. The publisher does not read that date: it posts the next day in the queue on each day after it is installed. The server was set up on 2026-12-05, so day 1 went out that day. Every post now goes out two days before its planned date, and the seasons in the posts follow the planned dates. The script prints this as a deliberate counter-example:

  {% highlight python %}
  print("The first post went out before the planned start. Is pass?",
        pub[0]["run_date"] < S["planned_start"])   # True: 2026-12-05 < 2026-12-07
  {% endhighlight %}

- **The server committed under a different identity.** On @the.little.sunlight, the publish commits from the server used a different git author from the rest of the history, because the identity was not set in that checkout. Small, but now a setup step.
- **The agent killed its own shell.** A `pkill -f` pattern for a background job matched the agent's own shell command line, and the shell exited.

## What would I tell the agent at the start next time?

1. **Content and constraints first, then the look.** Write the content rules before any image job.
2. **Do not copy the previous project's look.** Copy its process. Ask before you reuse anything that a viewer sees.
3. **Show rendered options and make one pick.** I decide from pictures on real slides, not from descriptions. State the weak point of each option.
4. **Change one thing at a time.** Same posts, same seeds, one variable per test. Control the palette as its own variable.
5. **Do not trust your own scores.** Use an independent reviewer for plans, samples and every report with numbers.
6. **Check that the metric measures what I hear or see.** When my perception and the metric disagree, test the metric first.
7. **Keep everything printed on the picture out of the picture.** Text, font and handle are set in code.
8. **Make the publisher fail before the first API call.** Check every file against the record, halt on any doubt, and never post twice. Read the start date.

So, in short: the agent did nearly all of the work for 2000 posts, and it was reliable where a script could check the result. The look, the voice and the name came from experiments that showed me real options, and from my choices among them; the agent's own picks and scores were the weakest part.

**Reference:**

- [@verses.selah on Instagram][vs]
- [@the.little.sunlight on Instagram][ls]
- [Simulation Basics - Side note: a coding agent made the videos][sidenote]
- [Claude Code][claude-code]

[vs]: https://www.instagram.com/verses.selah/
[ls]: https://www.instagram.com/the.little.sunlight/
[script]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261206_two_daily_channels/channel_facts.py
[sidenote]: https://www.thomaspaul.dev/2026/11/202611simulation-basics-side-note-an-agent-made-the-videos.html
[claude-code]: https://docs.anthropic.com/en/docs/claude-code/overview
