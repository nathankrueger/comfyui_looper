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
            // first image breaks away from the reef, the rest pulse gently
            "loop_iterations": 60,
            "prompt": "a neon jungle at night, psychedelic",
            "denoise_amt": "0.8 if n == offset else 0.6 + 0.1*sin(0.3*n)",
            "transforms": [
                {"name": "rotate", "angle": "2*sin(0.1*n)"},
                {"name": "zoom_in", "zoom_amt": 0.02}
            ]
        }
    ]
}
```

`denoise_amt` matters most. Around 0.5 to 0.65 the picture evolves. Below 0.4 it barely moves. At 1 the image before is ignored completely.

A scene can have a `goal`, such as `"Marge, recognizable, in a hair salon"`. It says what must stay recognizable, for whoever judges the pictures. The image model never sees it. Without one, the prompt is the goal.

Scenes can also use `loras`, `canny` (keep the outlines), and `con_deltas` (push away from one idea and toward another). The files in `data/` have examples of each.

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

`fisheye`, `perspective` and `wave` leave a thin black edge on every pass, and it can creep inward. Follow them with a small `zoom_in`.

## If a scene goes wrong

| What you see | Try |
|---|---|
| Fades to a blank or a single blob | Reroll from before it started, with denoise near 0.8 on that image |
| A dark frame closes in | Less `fisheye`, `perspective` or `wave`, or more `zoom_in` |
| The subject never appears | Higher denoise on the scene's first image, or put the subject first in the prompt |
| No connection between images | Denoise has reached 1. The workflow list warns about this |

An AI that watches for these and fixes them is [planned](docs/ai-supervision.md).

## Develop

```bash
./run_tests.sh
```

The tests do not need ComfyUI or a GPU. A run's folder holds the images, a copy of the workflow with any changes made to it, `events.jsonl` with everything that happened, and `takes/`. Takes are never deleted for you, so clear out that folder if you need the space. [CLAUDE.md](CLAUDE.md) describes how the code fits together.
