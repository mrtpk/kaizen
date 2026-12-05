"""Two daily channels: print every number that the post uses.

The code and the records of both channels are not public. facts.json is a snapshot of numbers from those
records, taken on the date in its "snapshot_date" field. Rows (one per day, per published post, per sweep
step) are copied as they are; the totals and checks below are computed from them. "source_sha256" holds
the sha256 of each private record, so the snapshot can be checked against the records later.

Run from the kaizen root:
  uv run --no-project python learnings/20261206_two_daily_channels/channel_facts.py
"""
import json
import re
from collections import Counter
from pathlib import Path

F = json.loads(Path(__file__).with_name("facts.json").read_text(encoding="utf-8"))
V, S = F["verses_selah"], F["little_sunlight"]


def verses_selah() -> None:
    rows = V["dataset_rows"]
    r1, r2, r3 = V["round1"], V["round2"], V["round3"]
    print("== verses.selah ==")
    print(f"days: {len(rows)}, clip length: {sorted({r['clip_s'] for r in rows})} s, "
          f"music families: {len({r['music_mood'] for r in rows})}, "
          f"seasons: {dict(Counter(r['season'] for r in rows))}")
    print(f"unique visual motifs now: {V['visual_motifs_unique']} (round 1 data: {r1['distinct_motifs']} motifs, "
          f"{r1['distinct_motif_theme_pairs']} motif-theme pairs, the commonest {r1['most_common_pair_count']} times)")
    print(f"quote length: {min(r['quote_chars'] for r in rows)} to {max(r['quote_chars'] for r in rows)} chars")
    print(f"testbed: {sum(V['testbed_models'].values())} models {V['testbed_models']}, "
          f"video models trained on {sorted(set(V['testbed_video_native_s'].values()))} s clips")
    print(f"round 1: {r1['images']} images ({r1['image_models']} models x {r1['styles']} styles), "
          f"{r1['music_beds']} beds, {r1['videos']} videos, {r1['job_records']} jobs, {r1['errors']} errors; "
          f"one music model returned {r1['minimax_len_min_s']} to {r1['minimax_len_max_s']} s "
          f"for a {r1['requested_len_s']} s request")
    print(f"round 2: {r2['backgrounds']} backgrounds, {r2['videos']} videos; ladder {r2['quote_chars_min']} to "
          f"{r2['quote_chars_max']} chars (first 20 days: {r2['first20_chars_min']} to {r2['first20_chars_max']}); "
          f"paper margin on {r2['hidream_margin_plates']} of {r2['plates_per_model']} HiDream plates, "
          f"{r2['flux_margin_plates']} of {r2['plates_per_model']} FLUX plates; "
          f"type cap {r2['type_cap_old_px']} -> {r2['type_cap_new_px']} px")
    print(f"round 3: {r3['opacity_stills']} stills, {r3['videos']} videos, {r3['new_beds']} beds; "
          f"opacity {r3['opacities_pct']} %, chosen {r3['chosen_opacity_pct']} % with a {r3['blur_px']} px blur; "
          f"a flat panel needs {r3['flat_needs_pct']} %")
    sweep = V["round3_sweep_rows"]
    for r in sweep:
        print(f"  steps {r['steps']:>4}: floor {r['floor_dbfs']} dBFS, A-weighted {r['floor_dba']} dBA, "
              f"above 12 kHz {r['hf_pct']} %")
    print(f"  share of the unweighted floor below 20 Hz: {r3['subsonic_share_pct']} %")
    print(f"  net gain: {r3['denoise_net_dba']} dBA")
    print(f"production audio steps: {V['production_audio_steps']}; "
          f"caption emoji pairs changed by hand: {V['captions_emoji_pairs_changed_by_hand']}")
    pub = V["published_rows"]
    print(f"published: {len(pub)} posts, day {pub[0]['day']} on {pub[0]['run_date']}, "
          f"day {pub[-1]['day']} on {pub[-1]['run_date']}")
    print()
    by = {r["steps"]: r for r in sweep}
    print("Round 1 images = 140. Is pass?", r1["images"] == 140)
    print("Every day has its own visual motif. Is pass?", V["visual_motifs_unique"] == len(rows))
    print("Unweighted floor at 1000 steps is worse than at 500. Is pass?",
          by[1000]["floor_dbfs"] > by[500]["floor_dbfs"])
    print("A-weighted floor at 1000 steps is the lowest. Is pass?",
          by[1000]["floor_dba"] == min(r["floor_dba"] for r in sweep))
    print("Energy above 12 kHz at 1000 steps is more than twice that at 300. Is pass?",
          by[1000]["hf_pct"] > 2 * by[300]["hf_pct"])
    print("Posts are in day order with no gap. Is pass?", [r["day"] for r in pub] == list(range(1, len(pub) + 1)))
    print()


def little_sunlight() -> None:
    days = S["day_rows"]
    run = S["sample_run"]
    print("== Little Sunlight ==")
    counts = Counter(d["slides"] for d in days)
    print(f"days: {len(days)}, slides: {sum(d['slides'] for d in days)}, "
          f"by slide count {dict(sorted(counts.items()))}, "
          f"days with the mascot: {sum(d['mascot'] for d in days)}")
    print(f"sample run: {run['days']} days, {run['slides']} slides ({run['distinct_images']} distinct images), "
          f"{run['minutes'] // 60} h {run['minutes'] % 60} min, {run['styles_tested']} styles "
          f"({run['styles_failed']} failed), {run['rerolls']} re-rolls, {run['image_jobs']} image jobs at a "
          f"median of {run['median_job_s']} s (denoising {run['denoise_s_of_job']} s of it)")
    print(f"fonts: {run['fonts_in_first_trial']} in the first trial, {run['font_pairings_shown']} pairings shown; "
          f"placement versions: {run['placement_versions']}; "
          f"director picks the user changed: {run['user_changes_of_director_picks']}")
    print(f"director's mean style scores: {S['style_mean_director']}")
    img = S["images"]
    note = S["rerender_note"]
    total = int(re.search(r"(\d+) clips", note).group(1))  # type: ignore[union-attr]
    fixed1 = int(re.search(r"fixed (\d+)", note).group(1))  # type: ignore[union-attr]
    fixed2 = int(re.search(r"the other (\d+)", note).group(1))  # type: ignore[union-attr]
    print(f"raw images: {img['raw_images']}, failed bulk items: {img['bulk_failed']}; re-rendered {total}: "
          f"{fixed1} by a new seed, {fixed2} by a pick from {img['candidates_per_clip']} candidates")
    print(f"prompt v2 test: {img['prompt_v2_figures']} figures on {img['prompt_v2_test_slides']} slides")
    c = S["captions"]
    print(f"caption first line: at most {c['max_chars']} chars, {c['emoji_min']} to {c['emoji_max']} emojis "
          f"from {c['allowed_emoji']} allowed; tests: {S['tests']}")
    pub = S["published_rows"]
    print(f"planned start {S['planned_start']}, first post {pub[0]['run_date']}")
    print()
    print("3928 slides, one raw image each. Is pass?", sum(d["slides"] for d in days) == img["raw_images"])
    print("Re-render fixes add up. Is pass?", fixed1 + fixed2 == total)
    print("The mascot is on about 1 day in 2. Is pass?", abs(sum(d["mascot"] for d in days) - len(days) / 2) <= 5)
    print("The first post went out before the planned start (a counter-example: prints False when on time). Is pass?",
          pub[0]["run_date"] < S["planned_start"])


if __name__ == "__main__":
    verses_selah()
    little_sunlight()
