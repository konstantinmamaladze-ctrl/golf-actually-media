# Golf, Actually — shorts pipeline

Vertical golf shorts ("golf facts that sound fake — all true") with an AI voiceover,
animated 3D-style golf scenes, synthesized music and a cover image.

- `tool/make_short.py` — spec JSON in, finished MP4 (1080×1920, 30 fps, −14 LUFS) and cover PNG out
- `tool/scenes3d.py` — procedural backdrops: dimpled ball, course (day/sunset/morning), moon, putting green,
  and `replay`: a 3D re-creation of a real hole and the actual shot(s) (see below)
- `tool/brand.py` — profile picture and channel banner
- `specs/` — every video's spec, named `YYYY-MM-DD-a.json`, `-b.json`
- `log.json` — every topic already used (never repeat one) plus `requests` to use first
- `videos/YYYY-MM-DD/` — each day's MP4s and cover PNGs (lowercase-hyphen names); folders older than 14 days are deleted

## Daily run

1. Setup: `pip install --break-system-packages kokoro-onnx soundfile scipy`.
   The Kokoro voice model downloads itself from GitHub on first run.
2. Read `log.json`. Take topics from `requests` first; never reuse anything in `made`.
3. Research 2 new golf videos with web search. Every number and claim needs a reliable source;
   drop anything you can't confirm. Rotate formats: "N golf facts that sound fake", "how rare is…",
   "by the numbers", "myth vs fact", golf history, gear science, rules oddities.
4. Write two specs (copy the structure of the newest files in `specs/`): hook → 2–5 fact scenes → end CTA,
   45–75 s, voice `am_michael` at speed 1.15, a `bg` per scene and a `thumbnail` block.
   **Show what actually happened (owner request, 2026-12-13).** Every fact scene about a specific real event
   (a hole-in-one, an albatross, a record drive, a famous putt, a ball into the water…) must re-create that
   event on screen with a `replay` background, using the real details you found: hole number, length, par,
   carry/roll distances, where the ball finished. Research those details too; if one isn't known, use a
   plausible layout but put only sourced numbers in labels, counters and captions. Time the shot to the
   voice line that describes it (`cue`). Replay scenes usually need no `visual` panel. For events that
   aren't a shot on a hole, use the closest fitting scene (e.g. `moon` for Alan Shepard), or add a new
   backdrop kind to `tool/scenes3d.py` when that's quick, and commit it. Keep re-creations generic:
   no real people's likenesses, logos or broadcast footage. Generic facts (rules, prices, odds) keep the
   usual backdrops and visual panels.
5. Render: `python3 -I tool/make_short.py specs/<file>.json out/<a|b>` (add `--stills` first to check layout).
6. Copy MP4s + covers to `videos/<date>/`, add both videos to `log.json` `made`, delete video folders older
   than 14 days, commit and push to main (`out/` is gitignored).
7. Schedule the posts in Buffer automatically (owner approved auto-posting on 2026-12-08), using the
   raw.githubusercontent.com URLs of the MP4s on main: video A today 18:00, video B tomorrow 12:00
   (Europe/Berlin), YouTube type `short`, category 17 Sports. Buffer allows max 3 YouTube posts per
   day: check what is already scheduled/sent that day and move a post to the next free day if needed.
   Instagram (`golf_actually_34`) is connected as a `business` account since 2026-12-09: schedule the
   Reels automatically at the same times as YouTube (type `reel`, shareToFeed). Only if it ever shows
   as a personal `profile` again, save the Reels as drafts and tell the owner to reconnect it.
   Attach videos as `{"video": {"url": "<raw MP4 URL>"}}`; Buffer's upload_asset lacks permission.

## `replay` backdrop: re-creating the real shot

World coordinates are yards: `x` left(−)/right(+) of the tee line, `y` distance from the tee. The camera
sits behind the tee, slightly to the side, so ball flights show as arcs with a tracer.

```json
"bg": {
  "kind": "replay", "tod": "day",                       // day | sunset | morning
  "hole": {
    "length": 450, "par": 4,
    "green": [0, 450], "green_r": 16,                   // green centre (default [dogleg, length])
    "route": [[0, 0], [10, 250], [0, 450]],             // fairway centreline for doglegs (optional)
    "fairway_width": 42,
    "bunkers": [[-22, 430, 9, 6]],                      // [x, y, rx, ry]
    "water": [[0, 80, 26, 22]],                         // [x, y, rx, ry]
    "path": [[34, 250], [52, 450], [70, 787]],          // cart path polyline (optional)
    "other_greens": [[30, 470, 14]],                    // [x, y, r] other holes' greens (optional)
    "label": "Winterwood, 5th hole · 450-yd par 4"      // caption strip at the bottom
  },
  "shots": [                                            // played in order; each starts at cues[cue] + delay
    {"from": [0, 0], "to": [2, 435], "height": 48, "curve": 0, "cue": 1, "delay": 0.2, "dur": 2.8},
    {"from": [2, 435], "to": [3, 515], "type": "roll", "hops": 2, "hop_height": 6, "via": [], "cue": 2, "dur": 2.0}
  ],
  "finish": "hole",                                     // optional: ball drops into the cup + flash
  "counter": {"unit": "yd", "final": 515},              // optional live distance tag on the ball
  "result": "HOLE-IN-ONE!",                             // optional banner after the last shot
  "labels": [{"at": [66, 560], "text": "Cart path", "dx": 120, "dy": 0, "cue": 1, "delay": 1.5}],
  "camera": {"tee_x": 660, "far_x": 420}                // optional screen x of the tee and of the far end
}
```

`type` is `air` (default; `height` = apex in yards, `curve` = sideways bend in yards) or `roll`
(ground roll along `via` points, optional `hops`). For a hole-in-one, end the last shot at the `green`
centre and set `"finish": "hole"`.

Blow-up holes (balls in the water, woods, many strokes):

- shot `"splash": true` — the shot ends in water: ripple rings, the ball disappears until the next shot
- shot `"stroke": n` + bg `"tally": {"prefix": "STROKE", "bg": [r, g, b]}` — a pill above the caption strip
  showing the latest stroke count (only put sourced counts or simple arithmetic from them)
- shot `"tag": "3-wood"` — a small label above the ball while that shot is the latest one
- shot `"fresh": true` — hide earlier tracers from this shot on (keeps a zoomed close-up readable)
- bg `"zoom": [{"cue": 2, "delay": 0, "at": [x, y], "scale": 3, "dur": 0.7, "screen": [540, 1250]}, {"cue": 3, "scale": 1}]`
  — camera push-in on a world point (e.g. the pond in front of a green); `scale` 1 zooms back out
- hole `"island": true` — island green: the green (with a thin bulkhead edge) is drawn on top of the `water`
  (e.g. TPC Sawgrass 17th); add a `path` polyline as the walkway
- bg `"flag": [x, y]` — pin position when it isn't the green centre (front pin etc.); a holed ball must end here
- counter `"mult": 3, "unit": "ft"` — show the counter in feet (world units are yards);
  counter `"from_shot": n` — only show the counter from shot n on (e.g. hide it on missed attempts)
- hole `"big_trees": [[x, y, height, crown_r]]` — a large detailed tree; shots take `"z0"` / `"z1"` (start / end height
  in yards) so a ball can lodge up in it (`z1`) and be played out again (`z0`)
- hole `"tee": false` — no tee box (close-up views that start from an approach shot)
- shot `"splash": true, "floats": true` — splash, but the ball stays visible (half-submerged in the shallows)
- bg `"birds": [{"size": 40, "keys": [{"cue", "delay", "at": [x, y, z]}]}]` — gull whose beak follows the keys (z > 0 flies);
  give the ball a matching shot to have it carried off
- bg `"fins": [[cx, cy, rx, ry, phase, rad_per_s, size_px]]` — shark fins circling in the water
- bg `"markers": false` — hide the 100-yd marker pills (they get large when zoomed) Check the `--stills` contact sheet: the last frame of each scene
shows the full tracer and labels.

More `replay` options: hole `"trees": false` (open links land), hole `"border": y` (dashed country border across the hole),
hole `"mines": [[x, y], ...]` (warning signs), shot `"blast": true` (explosion where it lands), shot
`"until": {"cue", "delay"}` (forget that ball and tracer from then on), bg `"raft": {"r", "show_yd", "keys": [{"cue", "delay",
"at": [x, y]}]}` (floating green that moves; put `water` under it) and bg `"boat": {"size", "keys": [...]}`.

Props for `replay` (2026-12-20): hole `"craters": [[x, y, r]]`, bg `"bombs": [{"at", "cue", "delay", "px", "crater"}]` (fall, explode, leave a
crater), `"red_flags": [[x, y]]`, `"animals": [{"at", "kind": "cow"|"turkey", "size", "face", "walk", "graze"}]`, `"carts": [[x, y, length]]`,
`"people": [{"at", "k", "size", "sit", "cup", "run": {"cue", "delay", "to", "dur"}}]` (faceless spectators), `"drain": {"at": [x, y, rx, ry], "cue",
"delay", "dur", "balls"}` (lake empties and uncovers balls), shot `"caught": true` (ball vanishes into something), `"no_tee_ball": true`, label `"hold"`
(seconds), and `"insets": [{"kind": "pocket"|"cup"|"boot", "cue", "delay", "drop", "hold", "px": [screen x, y], "r", "at": [x, y]}]` (round close-up of
the ball dropping into the object). See `specs/2026-12-20-a.json` and `-b.json`.

## `putt` backdrop: short putts at true scale

Inches, origin = centre of the cup; cup, ball, putter and distance share one scale (`ppi` = pixels per inch). See
`specs/2026-12-19-a.json`. `shots` use `pts` (path), `cue`, `delay`, `dur`, `ease`; `"club": true` shows the putter,
`"holed": true` drops the ball, `{"whiff": true, "heading": deg}` swings over the ball without moving it. `measure` draws a
distance bracket, `labels` take `"hold"` (seconds) and `"red": true`, `"tally": true` shows each shot's `"stroke"`.

## `cliff` backdrop: a tee on top of a mountain

Side view with helicopter (`heli`), one `shot`, a live `drop_ft` counter, `labels` in screen pixels (`px`). See `specs/2026-12-19-b.json`.

## `map` and `cut` backdrops, boulder props (2026-12-21)

- `map`: raised-relief map of a real country (`mongolia`, `australia`, `england` in `tool/outlines.json`, Natural Earth public domain) with a ball
  hopping along a real `route` ([lon, lat] points): `view` {center, ppd, screen}, `trek` {cue, delay, dur, hops, hop_px}, `pins`, `places`, `stats`
  (live counters, `with_trek`), `follow` (dog | jeep), `critters` (sheep, dog, crow with `"carry": true`). See `specs/2026-12-21-b.json`.
- `cut`: `{"kind": "cut", "parts": [{"bg": {...}}, {"cue": 2, "delay": -0.1, "bg": {...}}]}` switches backdrops inside one scene
  (wide shot -> close-up; crisper than a big `zoom`). See `specs/2026-12-21-a.json`.
- `replay` extras: hole `"cacti": true` (desert), `"boulder": {"at", "r", "moves": [{"cue", "delay", "dur", "by"}]}`, people `"push": true`,
  `"reveal": {"at": [x, y, rx, ry], "cue"}` (glowing outline), `"club"` (iron resting on the ground), `"flag_h"` (flag height factor), `"cup_px"`.
- `replay` prop (2026-12-22): `"cars": [[x, y, length_yd, colour_k, face]]` parked saloon cars (e.g. a spectator car park); see `specs/2026-12-22-a.json`.
- `replay` prop (2026-12-23): `"throw": [{"from": [x, y, rx, ry], "to": [x, y, rx, ry], "cue", "delay", "dur", "n", "height", "seed"}]` — a crowd showering
  the tee/green with beer cans, paper cups and caps (celebrations); see `specs/2026-12-23-a.json`. Several aces in one scene: give each holed roll
  `"caught": true` (ball vanishes in the cup) and the next shot `"fresh": true`; `"finish": "hole"` only on the last one.

- `replay` props (2026-12-25): `"stands": [[x, y, width_yd, depth_yd, height_yd]]` grandstand facing the tee (rows of faceless spectators, white front
  railing a ball can hit: end a shot at the front edge with `"z1": 1`), `"tents": [[x, y, width_yd, depth_yd, ridge_yd]]` white hospitality marquee
  (land a shot on the roof with `"z1"` ≈ 0.8 × ridge, bounce off with `"z0"`). See `specs/2026-12-25-a.json`.

- `replay` prop (2026-12-26): `"rest_balls": [{"keys": [{"cue", "delay", "at": [x, y]}, {"cue", "delay", "dur", "at": [x, y]}], "tag", "tag_hold", "hide"}]` —
  another player's ball lying on the green (appears at its first key; later keys nudge it, e.g. knocked aside by a ricochet). For a
  carom ace, end a roll at the contact point and play a second roll into the cup. See `specs/2026-12-26-a.json` (also `putt` for a ball
  hanging on the lip: end one roll at the lip, start the holed one ~2 s later).

## `ice` backdrop: golf on a frozen sea (2026-12-24)

`{"kind": "ice", "seed": 3, "polar": false, "ball": "rest" | "flight" | "none" | "skua", "ball_color": [r, g, b], "snow": true, "bergs": 5,
"skua": {"cue", "delay", "dur"}}` — frozen fjord with icebergs and a smooth-ice "white" with an oversized cup (Greenland ice golf);
`"polar": true` = flat Antarctic sea ice with a volcano on the horizon. `"ball": "skua"` leaves a coloured ball on the ice until a brown skua swoops
in and carries it off. See `specs/2026-12-24-b.json`.
