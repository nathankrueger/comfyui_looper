# ComfyUI Looper

Makes psychedelic animations by feeding an image model's output back into itself. Each image is zoomed, twisted or recolored a little, then redrawn by the model, hundreds of times over. You write the scenes. The looper blends one into the next and exports a GIF or MP4.

It works with SDXL, SD3.5 and Flux through a [ComfyUI](https://github.com/comfyanonymous/ComfyUI) server, on the same machine or another one.

![The control page: the current image, a timeline of scenes, and the settings that made the image](docs/images/control-page.jpg)

## Set up

You need Python 3.10 or newer, a running ComfyUI, and at least one model in its `models` folder.

```bash
./install.sh          # Windows: install.bat
```

## Run it in the browser

```bash
source .venv/bin/activate
python comfyui_looper/main.py -I -c http://localhost:8188
```

Open http://localhost:5000, pick a workflow and press **Start**. For SD3.5 or Flux workflows, add `-w sd3.5` or `-w flux1d`.

While it runs you can:

- **Play** the images made so far, at 4 to 24 a second. At the newest image it carries on live.
- **Scrub** through every image on the timeline, or step with the arrow keys.
- **Change** the settings of one image or of the rest of the scene, and **reroll** from there. The images it replaces are kept in the run's `takes/` folder.
- **Pause** whenever you like. The **History** tab lists what happened, who did it and why.
- **Let the AI Director drive**, if you have [set it up](#the-ai-director).
- **Export** at any time, with music if you like.
- **Stop** and resume the run another day.

`run_interactive.sh` and `run_interactive.bat` can start ComfyUI for you as well. Run them with `-h` for the options.

> The page has no login, and anyone on your network can open it. Add `--host 127.0.0.1` to keep it to this machine.

## Run it unattended

```bash
python comfyui_looper/main.py -j data/evolution.json -t mp4 -a evolution.mp4 -x frame_delay:110
```

Images go to `output/<workflow>_<time>/`, and the run can be opened from the browser later. If ComfyUI becomes unreachable, the run waits up to 30 minutes for it. Any other error ends it. Leave out `-i` to have the first image drawn from the prompt, or pass `-i photo.png` to start from a picture.

| Option | Meaning |
|---|---|
| `-w` | Model family: `sdxl` (default), `sd3.5`, `flux1d` |
| `-o` | Output folder |
| `-p` | Repeat the whole run this many times |
| `-z` | Keep the images in one zip file |
| `-t`, `-a` | Animation type (`gif` or `mp4`) and file name |
| `--morph` | Turn each scene into the next over this many images, see [below](#from-one-scene-to-the-next) |
| `-x name:value` | Animation settings: `frame_delay` (ms), `max_dim` (px), `v_bitrate`, `mp3_file`, `bounce` |
| `-l file` | Only write out every image's final settings, without drawing |

## Write a workflow

A workflow is a JSON file with a list of scenes. Anything a scene leaves out carries over from the scene before. Lines starting with `//` are comments.

```json
{
    "version": 1,
    "all_settings": [
        {
            "loop_iterations": 40,
            "checkpoint": "sdXL_v10VAEFix.safetensors",
            "prompt": "a glowing coral reef, psychedelic, vivid colors",
            "neg_prompt": "blurry, dull",
            "denoise_steps": 30,
            "denoise_amt": 0.55,
            "cfg": 7,
            "transforms": [
                {"name": "zoom_in", "zoom_amt": 0.03}
            ]
        },
        {
            // the reef turns into a jungle over 8 images, and then the jungle pulses gently
            "loop_iterations": 60,
            "morph": 8,
            "prompt": "a neon jungle at night, psychedelic",
            "denoise_amt": "0.6 + 0.1*sin(0.3*n)",
            "transforms": [
                {"name": "rotate", "angle": "2*sin(0.1*n)"},
                {"name": "zoom_in", "zoom_amt": 0.02}
            ]
        }
    ]
}
```

`denoise_amt` matters most. Around 0.5 to 0.65 the picture evolves. Below 0.4 it barely moves. At 1 the image before is ignored completely.

A scene can have a `goal`, such as `"a green frog playing a golden saxophone in a jazz club"`. It says what must stay recognizable, for whoever judges the pictures. The image model never sees it. Without one, the prompt is the goal.

Scenes can also use `loras`, `canny` (keep the outlines), and `con_deltas` (push away from one idea and toward another). The files in `data/` have examples of each.

### From one scene to the next

![A fox in a yellow raincoat turns into a frog with a saxophone over eight images](docs/images/morph.jpg)

`"morph": 8` turns the scene before into this one over 8 images. Put it in a scene, or next to `version` for every scene that has none of its own. `--morph 8` and the field above the workflow list do the same for one run. 5 to 10 works well, and 0 turns it off.

Denoise alone can hardly do this. Up to some value the old picture stays, and a little above it the new one is there in a single step. So the looper takes that single step first, on the side, and uses the result as a destination. Each image of the morph takes over some more patches of it, and the model redraws the mixture. That costs one extra image per scene.

- During a morph, its own denoise replaces the scene's, so an older `0.8 if n == offset` kick does no harm.
- If the picture still loses the subject after the morph, the scene's effects are stronger than its denoise can repair. A strong `spiral` or a `kaleidoscope` does that.
- `kaleidoscope` and `mirror` turn any picture into another one at once. During a morph they only come in with the destination.
- The destination pictures are in the run's `morphs/` folder. Rerolling the first image of a morph draws a new one.

### Keep a scene alive

A loop decays: detail melts, one color takes over, and the subject grows out of the frame. `"hold": 0.25` in the first scene prevents that, and the other scenes inherit it. It puts a quarter of the picture that the scene began with back into every image, so the subject stays while everything keeps moving. 0.12 to 0.35 is the useful range.

`"picture": "data/img/fox.png"` gives a scene the picture to turn into and hold on to. Without one, the model draws it.

### Expressions

Most numbers can be a formula instead, worked out for every image:

- `n` is the image's position in the whole run, `offset` is where the scene starts, `total_n` is the length of the run.
- **Use `(n-offset)` for anything that should start fresh in each scene.** A ramp written with plain `n` keeps growing from the first scene on.
- Functions include `sin`, `cos`, `sqrt`, `abs`, `min`, `max`, `floor`, `ceil` and `relu`.
- `get_power_at_freq_range(low, high)` is the strength of the music between two frequencies in Hz. It needs `-x mp3_file:song.mp3`.

### Transforms

Applied in order, before each image is redrawn:

| | |
|---|---|
| Camera | `zoom_in`, `zoom_out`, `zoom_in_left`, `zoom_in_right`, `zoom_in_up`, `zoom_in_down`, `pan`, `rotate`, `perspective` |
| Bend | `wave`, `spiral`, `ripple`, `elastic`, `fisheye` |
| Fold | `fold_vertical`, `fold_horizontal`, `squeeze_wide`, `squeeze_tall`, `mirror`, `kaleidoscope` |
| Color | `hue_shift`, `color_channel_offset`, `contrast_brightness`, `pixelate` |
| Blend | `paste_img`, `blend_ref` |

`python comfyui_looper/main.py -h` lists their parameters, and `python scripts/generate_transform_examples.py` draws an example of each.

`kaleidoscope` and `mirror` make fine patterns, but no character survives them.

## If a scene goes wrong

| What you see | Try |
|---|---|
| Detail melts, or one color takes over | `hold` at 0.25, or 0.1 more than now |
| The subject grows until it is cut off | `zoom_in` at 0.02 to 0.03 |
| Nothing happens any more | Less `hold`, or a little `spiral` or `rotate` |
| Fades to a blank or a single blob | Reroll the rest of the scene from before it started, with a morph of 8 images |
| The subject never appears | Put it first in the prompt, with weight: `(green frog:1.3) character, plaid jacket, ...`. Then a morph into the scene |
| No connection between images | Denoise has reached 1. The workflow list warns about this |

## The AI Director

A vision model on your own computer can tune a workflow before a long run, and watch the run itself.

**Rehearse** a workflow first, with the button next to **Start** or with `--rehearse`. Every scene is played in short. The AI Director approves the picture that the scene grows out of, or has it drawn again. Then it scores the scene, changes what is weak and keeps the best try. The result is a new workflow in your list, with a picture for every scene. What the director knows about good scenes is in its [guide](comfyui_looper/supervisor/guide.md), which you can extend.

```bash
python comfyui_looper/main.py -I -j data/neon_hollow.json --rehearse
```

**During a run** it scores every few images how well the newest ones still show the goal of their scene. When a scene collapses or loses its subject, it goes back to the last good image, changes something from a [fixed list](comfyui_looper/supervisor/corrections.py), such as the prompt or the denoise, and tries again. After three tries it goes back to the best one and waits for you.

**Set it up:** you need a [llama.cpp](https://github.com/ggml-org/llama.cpp) server that loads models on request, with a model that can see. Copy `supervisor.example.json` to `supervisor.json` and fill in its address, the model's name and the path of the file with its API key, if it has one.

**Use it:** the workflow list then has a checkbox for it, and the control page shows what the AI Director is doing, with a line of scores above the timeline. The **AI Director** tab turns it on or off at any time and has its options. From the command line, add `--supervise`:

```bash
python comfyui_looper/main.py -j data/evolution.json -t mp4 -a evolution.mp4 --supervise --every 20 --tries 2
```

- **You are in charge.** If you change a setting or reroll, the AI Director stands by until you press **Hand back**.
- **Nothing is lost.** Images that it replaces are kept in `takes/`, and **History** says what it changed and why.
- **It costs some time.** A check takes about 6 seconds with SDXL. SD3.5 and Flux need the whole graphics card, so the two models take turns and a check takes about 25.
- **Give scenes a `goal`** that names what must stay recognizable. A long prompt makes a vague one.
- If the server is busy or gone, the run simply goes on without it.

[docs/ai-supervision.md](docs/ai-supervision.md) has the rules, the measurements and what is still missing.

## Develop

```bash
./run_tests.sh
```

The tests do not need ComfyUI or a GPU. A run's folder holds the images, a copy of the workflow with any changes made to it, `events.jsonl` with everything that happened, and `takes/`. Takes are never deleted for you, so clear out that folder if you need the space. [CLAUDE.md](CLAUDE.md) describes how the code fits together.
