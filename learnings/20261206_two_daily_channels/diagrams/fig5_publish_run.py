"""Figure 5: the gates of one unattended publish run, and what a failure does.

Source: the publisher documentation of both channels (not public).
"""

from _facts import SERIES
from figkit import table
from svglib import AMBER, EMERALD, INK, Diagram

d = Diagram(width=1100)
d.header("One publish run, and what stops it",
         f"{SERIES}  ·  the daily publisher on a small cloud server (both channels)",
         params="one post per UTC day  ·  a random time each day  ·  halt on any failure")

rows1 = [["step", "check", "on failure"],
         ["lock", "no other run is active", "exit, no change"],
         ["halt file", "no earlier failure is open", "skip until a person clears it"],
         ["git pull", "the record is current and clean", "halt before the post"],
         ["post check", "files and checksums match the content file", "halt before the post"],
         ["git preflight", "a commit and a push will work", "halt before the post"],
         ["in-flight", "an interrupted run is finished first", "record it, do not post twice"]]
y: float = 116
d.panel(y, 72 + 26 * len(rows1), 1, "What must be true before Instagram gets a call?",
        "Each check runs before the first API call; any failure stops the run.")
table(d, y + 84, rows1, [70, 260, 690], lambda i, j, v: AMBER[0] if j == 2 else INK)

y += 92 + 26 * len(rows1)
rows2 = [["step", "what happens", "after"],
         ["stage", "files go to a short-lived URL", "removed after the run"],
         ["publish", "media containers, then publish", "asks again if the reply is lost"],
         ["record", "day, media id, time, file hash", "commit and push the record"]]
d.panel(y, 72 + 26 * len(rows2), 2, "What happens during the post?",
        "Instagram fetches the files by URL; the record is the only file the job commits.")
table(d, y + 84, rows2, [70, 260, 690], lambda i, j, v: EMERALD[0] if j == 2 else INK)

y += 92 + 26 * len(rows2)
d.legend(30, y, [(AMBER, "failure path"), (EMERALD, "success path")])
y = d.footnotes(30, y + 40, [
    "Simplified: logs (kept 15 days, token redacted), the health check and the reboot path are left out.",
    "The post check with checksums came with @the.little.sunlight;"
    " @verses.selah checks that the video and caption exist.",
])
d.save(height=y + 10)
