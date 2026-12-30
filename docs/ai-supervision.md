# AI-supervised runs: plan

Status, 2026-12-30: phase 1 of the build order is done. Everything about judging and correcting is still a proposal. The numbers were measured on the machine it is meant for: an RTX 4090 (24 GB), 64 GB of RAM, with ComfyUI and sidekick (llama.cpp) both running on Windows.

## Summary

While a run is going, Muse looks at the latest images every N frames and scores them against the scene's goal. If a scene has collapsed or lost its subject, the supervisor rewinds to the last image that scored well, changes something, and tries again. After a set number of failed tries (3 by default) it pauses and asks you, or keeps the best attempt and goes on.

- **Muse can judge this.** On 26 images from your own runs that I had labelled first, one threshold on its goal score separated all 10 bad ones from all 16 good ones.
- **With SDXL, no swapping is needed.** A trimmed Muse and SDXL fit on the card together. A check costs about 6 seconds, roughly one image.
- **With SD3.5 and Flux, they have to take turns.** A check then costs about 21 to 26 seconds.
- **What is not known yet** is whether Muse picks good *corrections*. Phase 3 tests that before anything runs unattended.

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

Trimmed Muse is the same model file with two extras left out: a long context (3.3 GiB) and the drafter, a small helper model that only speeds up writing (2.2 GiB). A check needs about 2,000 tokens, so 8K is plenty. The 26-image test used full Muse, so repeat it on the trimmed one before relying on it.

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

That leaves about 0.5 GiB. A game or a video editor would use it up, and Windows would then move part of a model to system RAM, which is slow rather than fatal. I tested only short stretches this way. So the supervisor should watch image times and fall back to taking turns if they jump.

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

Your two runs went wrong 4 times in 731 images. For SDXL that gives **19 when sharing and 34 when taking turns**. I suggest starting a little more cautiously, at 15 and 25, both adjustable. Two runs is thin evidence for the rate, so the event log should feed this once real numbers exist.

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

**On every image, for free.** The detail in a shrunken gray copy, and the share of the picture that is flat. This caught the white blob and the blank donut in `output/test`. A trip calls Muse immediately. It cannot catch a richly drawn picture of the wrong thing, such as the Marge scene that had no Marge in it.

**Every N images, with Muse.** It gets one sheet of the last six images (every second one) and the scene's goal, and returns scores from 0 to 10 for *goal match* and *image health*, plus a sentence on what it sees. That is about 1,600 tokens per check, instructions included.

What the test on 26 labelled images showed:

- `goal match ≤ 4` flagged all 10 bad images and none of the 16 good ones.
- Muse's own verdict ("ok", "watch", "rewind") missed 5 of the 10. **So the program decides from the scores, not from the verdict.**
- Its guess at the last good image was often empty. **So the supervisor keeps every score and picks the rewind point itself.**

Caveats: I wrote the labels, chose the threshold after seeing the scores, left out five borderline images, and both runs share a theme. Treat 4 as a starting point.

A new scene needs time to stop looking like the last one, so the first 15 images of a scene are scored but not acted on. Every scene also gets a check just before it ends, because the next scene starts from its last image.

## Correcting

### Goals

Each scene gets an optional `"goal"` in the workflow file, for example `"Marge, recognizable, in a hair salon"`. Without one, its prompt is the goal. A goal says what must stay recognizable, not how it should look, since the distortion is the point.

### What the supervisor may change

| Symptom | First thing to try | Then |
|---|---|---|
| Blank or blob | Rewind, new seed, denoise 0.8 on the first image | Raise denoise by 0.1 for the rest of the scene |
| Dark border closing in | Halve fisheye, wave and perspective | Remove them for the rest of the scene |
| Subject missing | Rewind, stress the subject in the prompt, denoise 0.8 on the first image | Raise CFG by 1 |
| Harsh or noisy | Lower CFG by 1 | Lower LoRA strength by a quarter |

The borders are measured, not guessed. On a white image, one pass of `fisheye` at 0.08 blackens 5.8% of the pixels, `perspective` 1.9% and `wave` 0.6%. `rotate` and `spiral` add none.

Muse chooses from this list and explains its choice. The program checks every value against fixed limits before using it. Muse may edit the prompt within the current scene, but can never change the goal, the scene lengths, the checkpoint, or anything outside the current scene.

### One incident

1. The score drops to 4 or below. Look again at the latest image alone, at a larger size, to rule out a fluke.
2. Rewind to the image after the last check that scored 7 or more, but not past the start of the scene.
3. Apply one correction. Draw 6 images. Check again.
4. A score of 6 or more ends the incident, and the correction stays until the scene ends. Otherwise rewind again and take the next step in the table.
5. After 3 tries, stop trying. Both parts are settings: `--tries` (default 3) and `--then`, which is `pause` (wait for you, the default) or `best` (keep the best-scoring take and carry on, for overnight runs).

Each scene also has a budget: at most as many redrawn images as the scene is long. Corrections can therefore never more than double the number of images drawn.

### Nothing is thrown away

A rewind moves the old images to `takes/` in the run folder with their settings, whoever asked for it. That makes "keep the best take" possible and lets you undo a decision the AI made while you were asleep. Supervised runs should store loose images, because the zip store rewrites the whole file on every rewind (1.3 GB for one of your runs).

Every change, rewind and problem goes into `events.jsonl` in the run folder. The control page lists them under History, with who did it and why, and marks rewinds on the timeline. Checks and scores will be added to both.

### Watching it work

The supervisor drives the run through the same server as the control page, so you can watch from any browser on the network and step in at any time. Phase 3 adds to the page:

- what the supervisor is doing: watching, judging, correcting (try 2 of 3), standing down, or waiting for you
- the latest scores and Muse's sentence on what it sees
- a score line along the timeline, so a slide is visible before it becomes a collapse

## Control from the command line

The supervisor, a person and any other agent should use the same controls. The web server already has most of them, so the command line is a thin client of it that prints JSON.

```bash
looper start data/evolution.json --supervise muse --every 25 --tries 3 --then pause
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

Two rules make it safe for an agent:

- `rewind` with changes is **one step**, so an agent that dies halfway cannot leave the run paused or half changed.
- **A person wins.** If you pause or change something, the supervisor stands down until you hand control back.

With this, a stronger model such as Claude can also supervise a run by calling the commands, with Muse or without it.

## Build order

Each phase is useful on its own.

1. **One loop.** *Done.* Batch mode and the web UI share one main loop, and batch mode honours saved changes. Added `takes/`, `events.jsonl`, the one-step rewind and scene goals. A change to the rest of a scene no longer spreads into later scenes, which the rule about staying inside the current scene depends on.
2. **Command line.** The commands above. *Done when an agent can start a run, spot a bad scene, rewind it with a change and export, using only these commands.*
3. **Watching only.** The GPU handover, the free check and the Muse check, logging what it *would* do and showing it on the control page. Then a replay test: rewind the 10 known bad spots, compare no change, a new seed, the table above and Muse's own choice, 10 images each. That is 400 images, about 40 minutes of GPU time. *Go on only if corrections clearly beat a plain new seed.*
4. **Correcting.** The incident steps, limits and budgets, and what to do when the tries run out.
5. **Unattended.** Best take, notifications, and a suggested N from the event log.

## Fix the workflows first

Part of what looks like drift is in the workflow files. In `simpsons.json` and your `simpsons_mod.json`, scenes 5 and 12 use a ramp such as `0.55 + (0.1/50)*n`. `n` counts from the start of the *run*, so by scene 5 denoise is already over 1 and gets capped. All 110 images in those scenes are drawn from scratch and ignore the image before. `(n-offset)` counts from the start of the scene. The workflow list now warns about this.

Interactive runs since March also used the section's seed for every other image, which can burn patterns into the picture. That is fixed.

## Decisions

- **When the tries run out:** configurable. 3 tries, then pause, by default.
- **Prompts:** the AI may edit them within a scene.
- **Sidekick:** faster loading, normal priority and `muse-lite` are all in place.
