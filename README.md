# Golf, Actually — shorts pipeline

Vertical golf shorts ("golf facts that sound fake — all true") with an AI voiceover,
animated 3D-style golf scenes, synthesized music and a cover image.

- `tool/make_short.py` — spec JSON in, finished MP4 (1080×1920, 30 fps, −14 LUFS) and cover PNG out
- `tool/scenes3d.py` — procedural backdrops: dimpled ball, course (day/sunset/morning), moon, putting green
- `tool/brand.py` — profile picture and channel banner
- `specs/` — every video's spec, named `YYYY-MM-DD-a.json`, `-b.json`
- `log.json` — every topic already used (never repeat one) plus `requests` to use first
- Video files and covers are attached to GitHub Releases, one release per day (tag `YYYY-MM-DD`)

## Daily run

1. Setup: `pip install --break-system-packages kokoro-onnx soundfile scipy`.
   The Kokoro voice model downloads itself from GitHub on first run.
2. Read `log.json`. Take topics from `requests` first; never reuse anything in `made`.
3. Research 2 new golf videos with web search. Every number and claim needs a reliable source;
   drop anything you can't confirm. Rotate formats: "N golf facts that sound fake", "how rare is…",
   "by the numbers", "myth vs fact", golf history, gear science, rules oddities.
4. Write two specs (copy the structure of the newest files in `specs/`): hook → 2–5 fact scenes → end CTA,
   45–75 s, voice `am_michael` at speed 1.15, a `bg` per scene and a `thumbnail` block.
5. Render: `python3 -I tool/make_short.py specs/<file>.json out/<a|b>` (add `--stills` first to check layout).
6. Upload MP4 + cover to a release tagged with the date; commit specs and the updated `log.json`.
7. Schedule the posts in Buffer automatically (owner approved auto-posting on 2026-12-08), using the
   raw.githubusercontent.com URLs of the MP4s on main: video A today 18:00, video B tomorrow 12:00
   (Europe/Berlin), YouTube type `short`, category 17 Sports. Buffer allows max 3 YouTube posts per
   day: check what is already scheduled/sent that day and move a post to the next free day if needed.
   Instagram (`golf_actually_34`) is connected as a `business` account since 2026-12-09: schedule the
   Reels automatically at the same times as YouTube (type `reel`, shareToFeed). Only if it ever shows
   as a personal `profile` again, save the Reels as drafts and tell the owner to reconnect it.
   Attach videos as `{"video": {"url": "<raw MP4 URL>"}}`; Buffer's upload_asset lacks permission.
