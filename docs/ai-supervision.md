# AI-supervised runs

Status, 2026-12-30: Muse can watch a run and correct it, from the control page or with `--supervise`. It can also rehearse a whole workflow in short and tune it before the long run (`--rehearse`). The pages call all of this the AI Director. The command line for other agents and some comforts for long unattended runs are still plans, and say so. The numbers were measured on the machine it is meant for: an RTX 4090 (24 GB), 64 GB of RAM, with ComfyUI and sidekick (llama.cpp) both running on Windows.

## Summary

While a run is going, Muse looks at the latest images every N frames and scores them against the scene's goal. If a scene has collapsed or lost its subject, the supervisor rewinds to the last image that scored well, changes something, and tries again. After a set number of failed tries (3 by default) it goes back to the best one, and then pauses and asks you, or carries on.

- **Muse can judge this.** On 26 images from your own runs that I had labelled first, one threshold on its goal score separated all 10 bad ones from all 16 good ones.
- **With SDXL, no swapping is needed.** A trimmed Muse and SDXL fit on the card together. A check costs about 6 seconds, roughly one image.
- **With SD3.5 and Flux, they have to take turns.** A check then costs about 21 to 26 seconds.
- **Whether its corrections help** is measured under [Does it work?](#does-it-work)

## Sharing the card between Muse and the image model

### What fits

| | VRAM |
|---|---|
| Card | 24.0 GiB |
| Muse as sidekick normally runs it | 22.3 GiB |
| Muse trimmed: 8K context, no drafter | 16.9 GiB |
| SDXL with two LoRAs, peak while drawing | 8.5 to 10.2 GiB |
| SDXL with five LoRAs, or four and Canny, peak | 10.3 to 10.4 GiB |
| SD3.5 Large Turbo, peak | 18.7 to 21.7 GiB |
| Flux schnell fp8, peak | 14.6 to 19.2 GiB |

Trimmed Muse is the same model file with two extras left out: a long context (3.3 GiB) and the drafter, a small helper model that only speeds up writing (2.2 GiB). A check needs about 2,000 tokens, so 8K is plenty.

By these numbers trimmed Muse and SDXL should not fit, but they do. ComfyUI measures free memory and keeps less loaded when there is less room. With both on the card:

- Images took 7.4 to 7.8 seconds, the same as SDXL alone (7.7 to 8.0).
- A judgement took 5.7 to 7.0 seconds. Muse's drafter would roughly halve that, but it needs another 2 GB.
- The peak was 23.5 of 24.0 GiB.

**More LoRAs and Canny fit too.** Half the scenes in `data/` use three to five LoRAs, so I ran the heaviest ones beside trimmed Muse:

| Scene | Seconds per image, alone | Beside Muse | While Muse is judging | Peak |
|---|---|---|---|---|
| `star_wars.json`, 5 LoRAs | 4.0 to 6.4 | 4.1 | 6.4 to 8.5 | 23.6 GiB |
| `petey.json`, 4 LoRAs and Canny | 8.5 to 11.1 | 8.8 to 11.5 | 9.1 to 11.4 | 23.5 GiB |

A judgement took 14 to 22 seconds while images were being drawn, against 6 to 7 with the card to itself. Pausing between images for a check is therefore quicker than judging alongside.

That leaves about 0.5 GiB. A game or a video editor would use it up, and Windows would then move part of a model to system RAM, which is slow rather than fatal. If that happens, set `"share": false` in `supervisor.json` and they take turns. *Not built:* noticing it from the image times and switching over by itself.

### What taking turns costs

One check, step by step, in seconds:

| Step | SDXL | SD3.5 Turbo | Flux schnell |
|---|---|---|---|
| Move the image model to RAM | 1.2 | 4.7 | 1.8 |
| Load Muse | 11.5 | 10.3 | 10.5 |
| Judge | 2.5 | 3.0 | 3.1 |
| Unload Muse | 1.8 | 1.8 | 1.8 |
| Extra time on the next image | 2.0 | 6.2 | 4.0 |
| **Total** | **19** | **26** | **21** |
| One image, for comparison | 7.7 | 6.5 | 5.6 |

How solid these are: these columns combine separate measurements of the same steps, except that SD3.5 and Flux were each measured as one sequence with a llama.cpp server of my own. SD3.5's first Muse load took 20 seconds and its second took 10. The table uses the second. Before the changes to sidekick below, one full SDXL round took 54 seconds.

The third way, SDXL and trimmed Muse sharing the card, is 6 seconds with no steps at all.

What that adds to a run, with your real SDXL speed of 6.0 seconds per image:

| | Every 10 images | Every 25 images | Added to 750 images at 25 |
|---|---|---|---|
| SDXL, sharing | 10% | 4% | 3 min |
| SDXL, turns | 32% | 13% | 10 min |
| SD3.5, turns | 40% | 16% | 13 min |
| Flux, turns | 38% | 15% | 11 min |

### How often to check

Checking rarely is not free either. A collapse found late means more images to throw away, on average half the interval. The best interval balances the two:

> N = √(2 × seconds per check ÷ (seconds per image × chance of trouble per image))

Your two runs went wrong 4 times in 731 images. For SDXL that gives **19 when sharing and 34 when taking turns**. The defaults are a little more cautious, 15 and 25. Two runs is thin evidence for the rate, so the event log should feed this once real numbers exist.

### Handing over the GPU safely

These rules come from what I saw while measuring:

1. **Ask ComfyUI to move its models to RAM, not to forget them.** Use `POST /free` with `{"unload_models": true}` only. Adding `free_memory` also clears its cache, and the next image then reloads from disk (22 to 32 seconds, not 9 to 13).
2. **Wait until the memory is really free.** `/free` answers at once and does the work later. Loading Muse as soon as it replies puts both on the card at once. Poll free VRAM instead.
3. **Unload Muse explicitly.** Sidekick keeps it for 10 idle minutes otherwise.
4. **Do not take sidekick away from someone.** It holds one model at a time. If another model is loaded, someone may be using it: skip this check and try again at the next one.
5. **Never let the judge stop a run.** If sidekick is down, slow or returns nonsense, log it and keep drawing.
6. **Do all the thinking in one visit.** While Muse is loaded, judge and also ask for the correction. That costs seconds. A second visit costs twenty or more.

System RAM is fine: with SD3.5 parked there and Muse loaded, at least 16 GB stayed free. The full-size `flux1-dev` (23.8 GB) was not tested. It does not fit on the card even alone, so expect it to be slower in every way.

### Changes to sidekick

Made on 2026-12-30 and tested with its own smoke test:

- **`muse` loads with `load-mode = dio`.** It reads the file straight from the SSD and skips the Windows file cache. Loading dropped from 41–49 seconds to 23–26.
- **The scheduled task runs at normal priority** (`-Priority 4` in `server/install-task.ps1`). Windows gives tasks a low priority by default, disk reads included. Loading dropped again, to 11–12 seconds.
- **`muse-lite` is new:** the trimmed Muse for sharing the card with SDXL. It uses 16.9 GiB and loads in 9 seconds.

`qwen4` stays on `mmap`, because its lookup table is meant to stay on the SSD.

## Noticing trouble

Two checks, because they catch different things.

**On every image, for free.** The detail in a shrunken gray copy (its entropy, in bits) and the share of the picture that is plain black. In two recorded runs, detail was 5.7 or more in every healthy image, and under 5.2 in the white blob and most of the blank donut in `output/test`. Below 5.2, or with 30% black, Muse is called immediately. If it does not mind, it is called again only when the picture gets clearly emptier still. It cannot catch a richly drawn picture of the wrong thing, such as the Marge scene that had no Marge in it.

**Every N images, with Muse.** It gets one sheet of the last six images (every second one) and the scene's goal, and returns scores from 0 to 10 for *goal match* and *image health*, plus a sentence on what it sees. That is about 1,600 tokens per check, instructions included.

**A second look before acting.** If the sheet scores badly, or the free check found nothing much in the picture, Muse sees the latest image again, alone and larger. That score is the one that counts, and in the same visit it suggests a correction.

The prompts the supervisor uses, with trimmed Muse, on 24 images from my earlier test that I had labelled good or bad beforehand:

| | Bad images (9) | Good images (15) |
|---|---|---|
| Goal score on the sheet | 0 to 5 | 4 to 9 |
| Goal score on its own | 1 to 2 | 2 to 9 |
| Health score, both | 3 to 9 | 6 to 9 |
| Judged lost | 9 | 1 |

- The one bad image that got a 5 on the sheet was a washed-out donut. The free check catches it, and on its own it scored 2.
- The one false alarm was a scene about Lisa playing the saxophone that showed the saxophone and no Lisa. That is arguably right.
- **The program decides from the scores.** In the first test, Muse's own verdict ("ok", "watch", "rewind") missed 5 of the bad ones, and its guess at the last good image was often empty. So the supervisor keeps every score and picks the rewind point itself.

Caveats: I wrote the labels, chose the threshold after seeing the scores, left out borderline images, and both runs share a theme. Treat 4 as a starting point.

A new scene needs time to stop looking like the last one, so low goal scores in its first 15 images (or its first half, if that is shorter) and during a morph are not acted on. Every scene also gets a check just before it ends, because the next scene starts from its last image. After a score below 6, Muse looks again 6 images later, since the scene may be slipping.

## Correcting

### Goals

Each scene gets an optional `"goal"` in the workflow file, for example `"Marge, recognizable, in a hair salon"`. Without one, its prompt is the goal. A goal says what must stay recognizable, not how it should look, since the distortion is the point.

### What the supervisor may change

| Name | What it does |
|---|---|
| `fresh_start` | Draws the scene anew and morphs into that picture |
| `rewrite_prompt` | The same, with a new prompt from Muse |
| `drop_outline` | The same, with Canny turned off |
| `calmer_effects` | Zoom, spiral, rotation and all other movement at half strength, without kaleidoscope and mirror |
| `more_change` | Denoise up by 0.1 for the rest of the scene |
| `stronger_prompt`, `weaker_prompt` | CFG up or down by 1 (by 0.5 below 5) |
| `lighter_styles` | LoRAs at three quarters of their strength |
| `softer_edges`, `no_edge_effects` | Fisheye, wave and perspective at half strength, or without them |

Every try has a new seed. **No correction cuts:** where the picture has to be replaced, the old one turns into the new one over as many images as the run's own scene changes take, or 8 if it has none. See [From one scene to the next](../README.md#from-one-scene-to-the-next).

Muse picks from this list and gives a reason. It is told the scores of the scene so far and what has already been tried in it. If its choice is not possible or was tried before, the program takes the next best one for the kind of problem Muse named.

These effects used to bring in black borders. On a white image, one pass of `fisheye` at 0.08 blackened 5.8% of the pixels, `perspective` 1.9% and `wave` 0.6%, and the loop added them up. They now mirror the picture at its edge instead.

The program checks every value against fixed limits before using it. Muse may edit the prompt within the current scene, but can never change the goal, the scene lengths, the checkpoint, or anything outside the current scene.

### One incident

1. The goal score is 4 or below, or the health score 5 or below, on the sheet and in the second look.
2. Rewind to the image after the last check that scored 7 or more. If there is none, 6 will do. Otherwise go back to the start of the scene, but never past it.
3. Apply one correction, draw 6 images, or as many as it takes to get through a morph, and check again.
4. A score of 6 or more ends the incident, and the correction stays until the scene ends. Otherwise put the settings back, rewind again, and try another correction.
5. After 3 tries, bring back the attempt with the best goal score, which may be the scene as it was. One whose picture has collapsed only counts if they all have. Then pause and wait for you, or carry on. Both are settings: `--tries` (default 3) and `--then` (`pause` by default, `continue` for overnight runs). The scene is left alone from there on.

Each scene also has a budget: at most twice as many redrawn images as the scene is long. Corrections can therefore never more than triple the number of images drawn.

### Nothing is thrown away

A rewind moves the old images to `takes/` in the run folder with their settings, whoever asked for it. That makes "keep the best take" possible and lets you undo a decision the AI made while you were asleep. Supervised runs should store loose images, because the zip store rewrites the whole file on every rewind (1.3 GB for one of your runs).

Every check, change, rewind and problem goes into `events.jsonl` in the run folder. The control page lists them under History, with who did it and why, and marks rewinds on the timeline.

### Watching it work

The supervisor runs inside the server of the control page, so you can watch from any browser on the network and step in at any time. The page shows:

- what Muse is doing: watching, looking at an image, correcting (try 2 of 3), standing by, waiting for you, or unable to look and why
- its latest scores and its sentence on what it sees
- a line of goal scores above the timeline, so a slide is visible before it becomes a collapse
- an AI Director tab with its options and every check

**A person wins.** If you change something or reroll, Muse stands by until you press **Hand back**. A pause alone does not count: Muse goes on when you resume.

## Rehearsals

Most of the quality is decided before the long run starts. In a rehearsal, Muse sees each scene in short:

1. SDXL draws the first picture of the scene. Muse approves it or rewrites the prompt, up to four times.
2. The scene is played for its morph and 12 more images. Muse scores the goal, the health and the beauty of the result.
3. If any of them is under 8, Muse sets new values for hold, denoise, CFG, styles and movement, within fixed bounds, and the scene is played again.
4. The best attempt of every scene is saved as a new workflow, `<name>_tuned`, together with its picture. The long run starts each scene from that picture.

What it knows about good settings is in `comfyui_looper/supervisor/guide.md`, which it reads with every question.

## Does it work?

**Rehearsals: yes, on one show.** `data/neon_hollow.json` has four scenes. The first rehearsal took 25 minutes and settled three of them. The fourth lost its color. After its lessons went into the guide and the workflow, the second one took 10 minutes and settled all four at the first play, with 8 or 9 on every score. Those are Muse's own scores, not those of an audience.

**Hold: yes.** The same scene, 21 images long, with zoom 0.03 and denoise 0.5 to 0.55. Detail was 37 at the start.

| Hold | Detail at the end | Share of the most common color |
|---|---|---|
| none | 8 | 53% |
| 0.15 | 16 | 26% |
| 0.25 | 22 | 26% |

**Corrections during a long run: not measured yet.** They work as described, but nobody has compared long runs with and without them. The live supervisor also does not read the guide yet. Only rehearsals do.

## Control from the command line

*Not built yet.* `main.py --supervise` starts a supervised run. This is about control during a run.

The supervisor, a person and any other agent should use the same controls. The web server already has most of them, so the command line is a thin client of it that prints JSON.

```bash
looper start data/evolution.json --supervise --every 25 --tries 3 --then pause
looper status                              # where it is, scores, what the supervisor is doing
looper wait --images 25                    # returns early if the run pauses, fails or ends
looper look --last 6 -o sheet.jpg          # one picture to show a vision model
looper settings 140
looper rewind 131 --set denoise_amt=0.8 --rest-of-scene cfg=8 --reason "lost the subject"
looper pause | resume | stop
looper takes [restore 3]
looper events --follow
looper export run.mp4
```

`rewind` with changes is **one step**, so an agent that dies halfway cannot leave the run paused or half changed.

With this, a stronger model such as Claude can also supervise a run by calling the commands, with Muse or without it.

## Build order

Each phase is useful on its own.

1. **One loop.** *Done.* Batch mode and the web UI share one main loop, and batch mode honours saved changes. Added `takes/`, `events.jsonl`, the one-step rewind and scene goals. A change to the rest of a scene no longer spreads into later scenes, which the rule about staying inside the current scene depends on.
2. **Command line.** *Not built, postponed: the supervisor does not need it.* The commands above. *Done when an agent can start a run, spot a bad scene, rewind it with a change and export, using only these commands.*
3. **Watching.** *Done.* The GPU handover, the free check, the Muse check, and showing it all on the control page.
4. **Correcting.** *Done.* The incident steps, limits and budgets, and what to do when the tries run out.
5. **Rehearsing.** *Done.* See [Rehearsals](#rehearsals).
6. **Unattended.** *Partly done:* it can keep the best take and carry on. Missing: notifications, switching to taking turns when the card gets tight, and a suggested N from the event log.

## Fix the workflows first

Part of what looks like drift is in the workflow files. In `simpsons.json` and your `simpsons_mod.json`, scenes 5 and 12 use a ramp such as `0.55 + (0.1/50)*n`. `n` counts from the start of the *run*, so by scene 5 denoise is already over 1 and gets capped. All 110 images in those scenes are drawn from scratch and ignore the image before. `(n-offset)` counts from the start of the scene. The workflow list now warns about this.

Interactive runs since March also used the section's seed for every other image, which can burn patterns into the picture. That is fixed.

## Decisions

- **When the tries run out:** configurable. 3 tries, then the best one and a pause, by default.
- **Prompts:** the AI may edit them within a scene.
- **Sidekick:** faster loading, normal priority and `muse-lite` are all in place.
