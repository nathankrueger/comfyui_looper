# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

ComfyUI Looper generates psychedelic looping animations by repeatedly feeding img2img output back into a diffusion model via a remote ComfyUI server. It supports SDXL, SD3.5, and Flux.1D models, with features like audio-driven FFT parameter modulation, expression-based dynamic controls, 25+ image transforms, and an interactive web UI for live loop control.

## Commands

### Run tests
```bash
./run_tests.sh
```

### Run a single test
```bash
pytest tests/test_transforms.py::test_name
```

### Run headless (batch mode)
```bash
python comfyui_looper/main.py -w sdxl -i <input_img> -o <output_folder> -j <workflow_json> -p <passes> -t mp4 -a output.mp4 -x frame_delay:110 -x max_dim:768 -x v_bitrate:4000k
```

### Run interactive web UI
```bash
python comfyui_looper/main.py -I -P 5000 -w sdxl [-j workflow.json]
```
Without `-j`, opens workflow picker page. With `-j`, auto-starts the loop.

### Dump elaborated settings (no diffusion)
```bash
python comfyui_looper/main.py -j workflow.json -l output_log.txt
```

### Run transform tester
```bash
python scripts/transform_tester.py -i <input_img> -o <output_folder> -n <num_iterations>
```

### Generate transform example GIFs
```bash
python scripts/generate_transform_examples.py
```

### CLI flags
- `-c, --comfyui-url` — ComfyUI server address (default: `http://localhost:8188`)
- `-z, --zip-storage` — Store output images in a ZIP file instead of loose PNGs
- `-I, --interactive` — Launch Flask web UI
- `-P, --port` — Web UI port (default: 5000)
- `--host` — Address the web UI listens on (default: `0.0.0.0`). The UI has no login

## Architecture

### Core Loop (`comfyui_looper/workflow/looper_workflow.py`)
`looper_main()` is the only loop. Batch mode and the web UI both run it on a `LoopState`, which `open_run()` creates along with the run folder. It applies image transforms, calls `engine.compute_iteration()`, saves output and assembles the animation.

- Every command (stop, restart, pause) is handled at the top of the loop.
- Lost connections are retried with a growing delay. Any other error is shown as a warning and pauses the run, so the user can fix the cause and resume.
- `unattended=True` (batch mode) returns when done, raises errors instead of pausing, and gives up on a lost connection after 30 minutes.
- A restart moves the old images to `takes/<number>/` with a `take.json` that holds the overrides in force at the time. If moving fails, every image stays where it was.

`WorkflowEngine` is the abstract base class. Each model engine overrides `setup()`, `compute_iteration()`, and `resize_images_for_model()`.

### Unified API Engine (`comfyui_looper/workflow/api_engine.py`)
All models use the single `APIWorkflowEngine` class, which submits jobs to a remote ComfyUI server via HTTP. The `engine_factory.py` maps model names (`sdxl`, `flux1d`, `sd3.5`) to this engine with the appropriate model type.

### Dynamic Workflow Builder (`comfyui_looper/workflow/api_workflow_builder.py`)
Generates ComfyUI node graph JSON on-the-fly based on `LoopSettings`. Each model type has a builder function that handles checkpoint loading, CLIP encoding, LoRA chaining, ControlNet (Canny), and KSampler configuration. `BUILDER_MAP` maps model type strings to builder functions.

### Interactive Web UI (`comfyui_looper/interactive/`)
Flask-based web interface for live loop control:

- **`flask_app.py`** — REST API: workflow management (list/clone/edit/delete from `data/` and `data/user/`), image management (upload/list/serve from `data/img/`), loop control (pause/resume/restart from specific frame), frame-by-frame overrides, export (GIF/MP4), and settings introspection. Serves `picker.html` (workflow selection) or `index.html` (active loop control). `/api/image/<n>?width=N` returns a small JPEG. `/api/workflows` includes each file's scenes, warnings and load error.
- **`app_state.py`** — Thread-safe session orchestration: manages loop lifecycle, tracks current JSON file and output folder, creates image store instances.
- **`loop_state.py`** — Thread-safe shared state between the loop and Flask: `LoopStatus` (running/paused/stopped), pause/resume synchronization, restart requests (jump to any frame), overrides, iteration timing/ETA, export status tracking, elaborated settings cache. `begin_frame()` and `end_frame()` bracket each image and decide whether its result is still wanted.
- **`static/`** — Plain HTML, CSS and JavaScript with no build step. `app.css` (colors, controls) and `common.js` (`el()`, `api()`, `post()`) are shared. `index.html` + `loop.css` + `loop.js` are the control page, `picker.html` + `picker.css` + `picker.js` the workflow list. The accent color follows `--hue`, which `loop.js` samples from the frame on screen. Build elements with `el()`, which never treats text as HTML.

**Pause / Override / Restart semantics:**
- **Pause**: The in-flight GPU iteration finishes (can't cancel remote work) but its result is discarded — not saved to disk, `latest_image_index` and `iter` don't advance.
- **Resume** (no restart): Re-runs the discarded iteration with current (possibly overridden) settings. Never removes frames; always continues from where things left off regardless of viewed frame.
- **Overrides**: Accepted at any time. If one affects the frame in flight, that frame is redone. Values are checked by `parse_overrides()` before anything changes, then saved into the run folder's workflow JSON without losing its comments. Images that already exist are not regenerated.
- **Frame and scene overrides**: `frame_overrides` change one iteration. `scene_overrides` apply from an iteration to the end of its scene and may hold expressions. Both are keyed by iteration and laid over the elaborated workflow, which is never modified, so later scenes do not inherit them. Frame overrides win. The older `formula_overrides` (keyed by scene number) is converted on load.
- **Restart from frame N**: Moves images from N onward to `takes/`, regenerates frame N with a new seed (unless seed was explicitly overridden), then auto-resumes. N may be at most one past the latest image. Also works after the run has finished. `/api/restart` takes `overrides` and `scene_overrides` too, and applies all of it or none of it.
- **Events**: `events.jsonl` (`utils/event_log.py`) records every pause, change, restart and problem. Requests can carry `by` and `reason`. Without `by`, it was a person.
- **Seeds**: No two frames of a run share a seed unless the user set it. Repeating a seed burns its noise pattern into the picture.

### Settings System (`comfyui_looper/utils/json_spec.py`)
`LoopSettings` is a dataclass representing per-iteration config (prompts, seeds, denoise params, transforms, loras, canny, clip, etc.). `goal` is for whoever judges the images and is never sent to the model or changed by overrides. Read it with `SettingsManager.get_goal()`. Unset fields use sentinel values (`EMPTY_OBJECT`, `EMPTY_LIST`, `EMPTY_DICT`) that trigger inheritance from the previous `LoopSettings`.

`SettingsManager` handles JSON parsing (with `//` comment stripping), backward lookup for inherited settings, and expression evaluation. It pre-evaluates all iterations during `validate()` to catch errors early. `get_warnings()` reports settings that are legal but probably mistakes, such as denoise over 1.

Workflow JSON files live in `data/` (built-in) and `data/user/` (user-created via web UI).

### Expression Evaluation (`comfyui_looper/utils/simple_expr_eval.py`)
`SimpleExprEval` safely evaluates math expressions in string-typed settings. Automatic variables: `n` (iteration), `offset` (section start), `total_n` (total iterations). `n` counts from the start of the run, so ramps within a section need `(n-offset)`. Supports `sin`, `cos`, `sqrt`, `floor`, `ceil`, `%`, `//`, chained comparisons, etc. Custom functions like `get_power_at_freq_range(low_f, high_f)` enable FFT-driven effects.

Expressions work in: `denoise_amt`, `denoise_steps`, `cfg`, `con_deltas` strength, `loras` strength, `canny` fields, and transform parameters.

### Image Transforms (`comfyui_looper/image_processing/transforms.py`)
25 transform classes inheriting from `Transform` base class, discovered via `all_subclasses()`. Categories: zoom variants (5), fold/squeeze (4), distortions (wave, spiral, ripple, elastic, fisheye), geometric (rotate, perspective, pan, mirror, kaleidoscope), color (hue_shift, color_channel_offset, contrast_brightness), composite (paste_img, blend_ref), and retro (pixelate). Each transform has expression-evaluable parameters via `EVAL_PARAMS`.

### Image Store (`comfyui_looper/utils/image_store.py`)
`ImageStore` ABC with two implementations:
- `FilesystemImageStore` — Traditional loose PNG files in output folder. Better for runs with many restarts: the zip store rewrites the whole file each time
- `ZipImageStore` — Thread-safe storage in a single `images.zip` file

### Audio/FFT (`comfyui_looper/utils/fft.py`)
`WaveFile` handles MP3→WAV conversion and Welch power spectral density analysis. Used via `get_power_at_freq_range(low, high)`, in Hz, to modulate parameters by audio frequency content.

### Animation (`comfyui_looper/image_processing/animator.py`)
`make_animation()` creates GIF or MP4 from output image sequences. Supports frame delay, max dimension scaling, video bitrate, audio sync, and bounce (ping-pong) effects. Also has a standalone CLI entry point.

### ComfyUI Client (`comfyui_looper/utils/comfyui_client.py`)
HTTP/WebSocket client for communicating with remote ComfyUI server: image upload/download, workflow execution with async completion waiting, output image extraction from history. Rejections are turned into readable messages. Each client reuses one upload file on the server.

## Key Patterns

- **Sentinel-based inheritance**: `LoopSettings` fields default to sentinel values (`EMPTY_OBJECT`, `EMPTY_LIST`, `EMPTY_DICT`). `SettingsManager.get_setting_for_iter()` walks backward through previous settings to find the last explicitly-set value.
- **Expression strings**: Numeric fields can be strings containing expressions (e.g., `"0.2 + (0.5/35)*n"`). The `eval_expressions()` method in `SettingsManager` resolves these per-iteration.
- **pytest pythonpath**: `pytest.ini` sets `pythonpath=./comfyui_looper`, so internal imports use bare module names (e.g., `from utils.json_spec import ...`), not `comfyui_looper.utils.json_spec`.
- **ComfyUI dependency**: The project communicates with ComfyUI via HTTP API (`ComfyUIClient`). Tests that don't need ComfyUI can run without it.
- **Transform discovery**: Transform subclasses are auto-discovered via `all_subclasses(Transform)`, so adding a new transform just requires subclassing `Transform` with a `NAME` class attribute.
- **Thread-safe interactive loop**: The interactive mode runs the diffusion loop in a background thread, with `LoopState` providing lock-protected shared state for the Flask API to read/write.

## Planned

`docs/ai-supervision.md` is the plan for running headless under an AI supervisor (phase 1 of 5 is built): the GPU handover between the image model and Muse (with measurements), the judging and correction rules, and the command line.
