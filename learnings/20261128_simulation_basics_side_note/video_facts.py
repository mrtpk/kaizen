"""Simulation Basics, side note: measure the 28 published lesson videos.

Run from the kaizen root, with the folder that holds the videos (in the site repo: assets/videos/simulation):
  uv run --no-project python learnings/20261128_simulation_basics_side_note/video_facts.py <folder>
Needs ffprobe and ffmpeg on PATH. Prints every number about the videos that the post uses.
"""
import json
import re
import subprocess
import sys
from pathlib import Path


def probe(path: Path) -> dict:
    """Duration, size and video stream of one file."""
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams",
                          str(path)], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def loudness(path: Path) -> tuple[float, float]:
    """Integrated loudness (LUFS) and true peak (dBTP) with ffmpeg's ebur128 filter."""
    err = subprocess.run(["ffmpeg", "-nostats", "-i", str(path), "-filter_complex", "ebur128=peak=true",
                          "-f", "null", "-"], capture_output=True, text=True).stderr
    summary = err[err.rindex("Summary:"):]
    lufs = float(re.search(r"I:\s+(-?[\d.]+) LUFS", summary).group(1))   # type: ignore[union-attr]
    peak = float(re.search(r"Peak:\s+(-?[\d.]+) dBFS", summary).group(1))  # type: ignore[union-attr]
    return lufs, peak


def main() -> None:
    files = sorted(Path(sys.argv[1]).glob("l[0-9][0-9]-*.mp4"))
    rows = []
    for f in files:
        p = probe(f)
        v = next(s for s in p["streams"] if s["codec_type"] == "video")
        rows.append((f.name, float(p["format"]["duration"]), int(p["format"]["size"]),
                     v["width"], v["height"], v["r_frame_rate"], *loudness(f)))
    durs = [r[1] for r in rows]
    print(f"videos: {len(rows)}")
    print(f"length: {min(durs):.0f} s to {max(durs):.0f} s, total {sum(durs) / 60:.1f} min")
    print(f"size: {sum(r[2] for r in rows) / 1e6:.0f} MB, largest {max(r[2] for r in rows) / 1e6:.1f} MB")
    print(f"frames: {sorted({f'{r[3]}x{r[4]} at {r[5]}' for r in rows})}")
    print(f"loudness: {min(r[6] for r in rows)} to {max(r[6] for r in rows)} LUFS, "
          f"highest true peak {max(r[7] for r in rows)} dBTP")
    print()
    print("All 28 lessons have a video. Is pass?", len(rows) == 28)
    print("Every video is 1920x1080. Is pass?", all((r[3], r[4]) == (1920, 1080) for r in rows))
    print("No true peak above -1 dBTP. Is pass?", max(r[7] for r in rows) <= -1.0)


if __name__ == "__main__":
    main()
