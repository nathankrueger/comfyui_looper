# ComfyUI Looper Workflow JSON - Best Known Methods (BKM)

`comfyui_looper/supervisor/guide.md` is the short version of this for the vision model that tunes and supervises runs. If a rule changes here, change it there too. `data/neon_hollow.json` is a workflow written by these rules.

## Rules

### Rule 0: Hold On to the Scene
A loop decays. Every image is made from the one before, so detail melts, one color takes over and the subject grows out of the frame. Set `"hold": 0.25` in the first scene (the others inherit it). It puts a quarter of the picture that the scene began with back into every image, and most of its colors.

Measured with SDXL on the same scene, after 21 images:

| | Detail (37 at the start) | Share of the largest color |
|---|---|---|
| zoom 0.03, denoise 0.5, no hold | 8 | 53% |
| the same with `hold` 0.15 | 16 | 26% |
| zoom 0.03, denoise 0.55, `hold` 0.25 | 22 | 26% |

0.12 to 0.35 is the useful range. Below that a scene drifts, above it hardly anything moves.

### Rule 0b: The First Picture Decides
What is not in the picture that a scene begins with will not appear later. Check that one before tuning anything else. `--rehearse` does that with Muse, and saves the approved picture of each scene in its `picture`.

### Rule 0c: Give Every Character Its Own Material and Colors
"Psychedelic cartoon, vivid neon colors" in every scene makes every scene purple and teal, whoever is in it. What sets scenes apart is a material and a pair of colors near the end of the prompt: `(stained glass:1.3), thick black lead lines, sapphire blue and coral`. These work with SDXL: graffiti street art, vintage jazz poster, stained glass, thick oil paint, layered paper cut art, claymation, chrome airbrush art, blacklight velvet poster.

- Put scenes with opposite colors next to each other, such as crimson lava and then ice-blue paper.
- Set the styles per scene. `SDXL-PsyAI-v4` over 0.5 pulls everything toward purple: 0.2 to 0.4 for oil, paper and glass, 0.7 for blacklight.
- Give every scene its own movement too: a swing, a slow spiral, a ripple, a zoom toward one side.
- Give a character two or three moments, each with its own prompt, instead of one long scene. Within a scene `hold` keeps the pose, so what changes has to come from the next moment.
- If the background comes out plain, name three things that stand there and avoid "plain background, empty background". A weighted building or street pushes the character out, so leave those unweighted.

`data/neon_hollow_parade.json` is written this way.

**Minor characters by look, not name.** SDXL draws famous characters from their names (Homer, Bart, Lisa, Marge, Mr. Burns, Krusty). It does not know minor ones: "Kang and Kodos" gave a generic green alien in every attempt, and the director gave up after three corrections. Describe such a character by its shape, colors and clothes, and keep the name out or unweighted.

**Upside-down characters.** A character "floating in space" often comes out upside down and then blurs. "sitting upright on top of ..." with "(upside down:1.5)" in the negative prompt fixed it (goal 6 became 9).

**Faces toward the viewer.** In a 750-image run, a skateboarding character was seen from behind for a whole scene, and the director scored it 9. Put "facing the viewer, front view" right after the subject and "(from behind:1.4), back view" in the negative prompt.

**Defining colors need weight.** A character whose hair is its trademark came out with the wrong hair color, because its picture was drawn out of the previous scene's colors. Weight the right color, "(blue hair:1.4)", and put the wrong one in the negative prompt.

**Small groups.** A family of five on a couch gave melted faces, a misshapen baby and missing clothes. Show at most three characters per scene, and add "fully clothed" for groups.

**Hold no longer draws a second face.** `hold` used to mix the scene's picture back in at its original size while the scene zoomed in. That pulled the zoom back, which kept the subject in frame, but it also laid a smaller copy of every face into each image: cartoon eyes got rings and extra pupils. Now it moves the image part of the way back to where its picture was (`PLACE` times the hold), and then mixes the picture in where the image shows it (`align()` in `morph.py`). In 30-image tests of an owl and a fox, the eyes stayed single and sharp, and the zoom settled at about 1.4 times instead of running away. Runs made before this fix show the problem in every zooming scene with hold.

### Rule 1: Minimum Denoise Threshold
`denoise_amt` below 0.4 does basically nothing. Don't waste iterations on values that low unless you have a specific reason (e.g. a ramp-up expression that passes through low values briefly).

### Rule 2: Scene Transition Technique
Scenes should blend into each other. Set `"morph": 8` next to `version`, and every scene turns into the next over 8 images. A scene can have its own `morph`, and 0 lets it start at once. 5-10 is a good range.

Do not try to get this with denoise. It works like a switch: the old picture either stays, or the new one is there in one frame. The older pattern below is a hard cut, so use it only where a cut is wanted (with `"morph": 0`):
```
"0.8 if (n - offset) == 0 else <other expression>"
```

### Rule 3: Aggressive Zoom Degrades Edges
Zooming in too aggressively causes details to be lost at the edges, sometimes permanently. The lost edge content gets filled with artifacts that compound over iterations. Keep `zoom_amt` at 0.02-0.03. At 0.05 the subject is cut off within 20 images, `hold` or not. More than that only makes sense for a few images.

### Rule 4: Emphasis Frame Pattern
For a deliberate cut, use single-iteration sections (loop_iterations: 1) with high denoise (0.7-0.8) at major narrative beats, and no `morph`. Follow with a multi-iteration section (30-80 frames) at lower denoise (0.55-0.65) to let the scene "breathe" and evolve.

### Rule 5: Sine Oscillation for Organic Feel
Using `sin()` in denoise_amt expressions creates a breathing/pulsing effect that prevents the animation from feeling static. Common patterns:
- `"0.6 + 0.15*sin(0.4*n)"` - subtle pulse
- `"0.55 + 0.3*sin(0.3*n)"` - more dramatic oscillation
The frequency (0.2-0.4) controls how fast the pulse cycles. Keep amplitude reasonable so denoise doesn't drop below 0.4 (Rule 1).

### Rule 6: CFG Oscillation with relu()
Use `relu()` to keep CFG from dropping below a baseline:
```
"8 + relu(3*sin(n))"
```
This oscillates between 8 and 11, never going below 8. Adds variety without destabilizing generation.

### Rule 7: Ramps Need (n - offset)
`n` counts from the start of the whole run, not the section. A ramp written with plain `n` is only right in the first section. Later it starts far too high: `"0.55 + (0.1/50)*n"` in a section that starts at frame 250 is already 1.05. `denoise_amt` is capped at 1, and at 1 every frame is drawn from scratch and ignores the one before, so the section loses all continuity. Write `"0.55 + (0.1/50)*(n-offset)"`. The workflow list and the run log warn when denoise goes over 1.

---

## JSON Structure

### Top Level
```json
{
    "all_settings": [ ...array of LoopSettings... ],
    "version": 1
}
```

### LoopSettings Fields
| Field | Type | Notes |
|-------|------|-------|
| `loop_iterations` | int | Frames this section generates. Required per section. |
| `goal` | string | What must stay recognizable, e.g. `"Marge, recognizable, in a hair salon"`. For whoever judges the images; the model never sees it. Describe the subject, not the style, since distortion is the point. Default: the prompt. |
| `morph` | int | Over how many frames the scene before turns into this one. 0 = starts at once. Default: the top-level `morph` of the file. Not inherited from the section before. |
| `hold` | float/expr | How much of the scene's first picture goes back into every image, 0 to 1. See Rule 0. Default: off. |
| `picture` | string | An image that this scene turns into and holds on to, relative to the project folder. Without one, the model draws it. Not inherited. In the first scene it is also the starting image. |
| `seed` | int | Seed of the section's first frame only. Every other frame always gets a new one. Usually omitted. |
| `checkpoint` | string | Model checkpoint filename. Usually only set in first section. |
| `prompt` | string | Positive prompt. |
| `neg_prompt` | string | Negative prompt (optional). |
| `denoise_steps` | int/expr | Number of denoising steps. SDXL: 30-45, SD3.5: 8, Flux: 5-10. |
| `denoise_amt` | float/expr | Denoising strength 0.0-1.0. See rules above. |
| `cfg` | float/expr | Classifier-free guidance. Typical range: 4.0-8.0. |
| `canny` | object/null | Edge detection: `{low_thresh, high_thresh, strength}`. Set to `null` or `[]` to disable. |
| `con_deltas` | list | Conditional deltas: `{pos, neg, strength}`. Strength can be an expression. |
| `loras` | list | LoRA adapters: `{lora_path, lora_strength}`. Strength can be an expression. Strength typically 0.7-1.1. |
| `transforms` | list | Image transforms applied per iteration. See Transforms section. |

### Inheritance
Fields omitted from a section inherit from the previous section. This is the primary mechanism for reducing redundancy. Only specify what changes between sections. `goal` goes with the prompt: a section that inherits its prompt has the same goal, and a section with a new prompt and no `goal` uses that prompt.

### Comments
JSON files support `//` line comments, which are stripped during parsing.

---

## Expressions

### Variables
- `n` - Current iteration index (0-based, global across all sections)
- `offset` - The iteration number where the current section starts
- `total_n` - Total iterations across all sections
- `(n - offset)` - Local iteration index within current section (0-based)

### Available Functions
`sin`, `cos`, `sqrt`, `floor`, `ceil`, `abs`, `relu` (max(0, x)), `tanh`, `min`, `max`, `get_power_at_freq_range(low_f, high_f)` (FFT audio, frequencies in Hz)

Operators include `%`, `//`, comparisons such as `0 < n < 10`, and `a if test else b`.

### Common Expression Patterns

**Linear ramp:**
```
"0.4 + (0.3/35)*(n-offset)"  // 0.4 -> 0.7 over a 35-frame section (Rule 7)
```

**Sine oscillation:**
```
"0.6 + 0.15*sin(0.4*n)"  // Pulse around 0.6
```

**Conditional first-frame bump, a hard cut (Rule 2):**
```
"0.8 if (n - offset) == 0 else 0.6"
```

**Phase-based conditional:**
```
"0.005 if (n - offset) < 35 else 0"   // Apply for first 35 frames only
"1.0 if (n - offset) <= 50 else -1.0" // Switch direction mid-section
```

**CFG with floor via relu (Rule 6):**
```
"8 + relu(3*sin(n))"
```

---

## Transforms

All transform parameters marked with (expr) support expression strings. Transforms are applied in sequence — order matters.

### Zoom Transforms
Crop a portion of the image and resize back to original dimensions. Creates a "camera moving" effect over iterations.

**`zoom_in`** — Crop from center equally on all sides.
- `zoom_amt` (expr): Fraction to remove. 0.01-0.03 subtle, 0.05-0.09 dramatic. See Rule 3.
```json
{"name": "zoom_in", "zoom_amt": 0.03}
```

**`zoom_in_left`** — Crop from the right edge, keeping left content. Camera pans left.
- `zoom_amt` (expr)

**`zoom_in_right`** — Crop from the left edge, keeping right content. Camera pans right.
- `zoom_amt` (expr)

**`zoom_in_up`** — Crop from the bottom edge, keeping top content. Camera pans up.
- `zoom_amt` (expr)

**`zoom_in_down`** — Crop from the top edge, keeping bottom content. Camera pans down.
- `zoom_amt` (expr)

### Fold Transforms
Remove a strip from the center and push the two halves together, then resize. Creates a narrowing/compressing mirror effect.

**`fold_vertical`** — Remove a vertical strip from the center, push left and right halves together.
- `fold_amt` (expr): Width in pixels to remove (split evenly from center).
```json
{"name": "fold_vertical", "fold_amt": 20}
```

**`fold_horizontal`** — Remove a horizontal strip from the center, push top and bottom together.
- `fold_amt` (expr): Height in pixels to remove.

### Squeeze Transforms
Crop from the center and stretch back to original size. Similar to zoom but only along one axis, creating a stretching/squashing effect.

**`squeeze_wide`** — Crop horizontally from center, stretch width back. Makes image appear wider/stretched.
- `squeeze_amt` (expr): Fraction to remove. Use very small values: 0.005-0.025.
```json
{"name": "squeeze_wide", "squeeze_amt": 0.01}
```

**`squeeze_tall`** — Crop vertically from center, stretch height back. Makes image appear taller/stretched.
- `squeeze_amt` (expr): Same range as squeeze_wide.

### Distortion Transforms

All of these continue the picture past its edge, so none of them brings in black.

**`fisheye`** — Barrel distortion radiating from center. Positive values push outward (convex), negative values pull inward (concave).
- `strength` (expr): Distortion intensity. 0.1 mild, 0.21 strong. Can be negative for inverse.
```json
{"name": "fisheye", "strength": 0.15}
```

**`spiral`** — Twists the image around its center. Rotation amount increases with distance from center.
- `strength` (expr): Twist intensity in radians. Positive = counterclockwise. Try 0.5-2.0.
```json
{"name": "spiral", "strength": 1.0}
```

**`wave`** — Sine wave distortion applied as a mesh deformation. Direction alternates automatically based on iteration count (`n`) and `rate`.
- `strength` (expr): Wave amplitude in pixels. 8-12 typical.
- `period` (expr): Wavelength in pixels. 30 is common.
- `rate` (expr): Controls direction alternation speed. 4-8 typical.
```json
{"name": "wave", "strength": 10, "period": 30, "rate": 6}
```

**`ripple`** — Concentric circular wave distortion radiating from center. Like dropping a stone in water.
- `amplitude` (expr): Wave height in pixels.
- `wavelength` (expr): Distance between ripple rings in pixels.
- `phase` (expr, optional): Phase offset. Use expressions like `0.5*n` for animated ripples.
```json
{"name": "ripple", "amplitude": 5, "wavelength": 40, "phase": "0.5*n"}
```

**`elastic`** — Random smooth deformation (like viewing through textured glass). Uses Gaussian-filtered random displacement.
- `strength` (expr): Displacement magnitude.
- `smoothness` (expr): Gaussian sigma — higher = smoother/larger-scale warps.
- `seed` (expr, optional): Random seed for reproducibility.
```json
{"name": "elastic", "strength": 30, "smoothness": 5}
```

### Geometric Transforms

**`rotate`** — Rotate around center by a fixed angle per frame. Automatically crops to the largest inscribed rectangle (no black borders). Over many frames creates continuous rotation.
- `angle` (expr): Degrees per frame. 1.5-5.0 typical. Negative for clockwise.
```json
{"name": "rotate", "angle": 2.0}
```

**`perspective`** — 3D perspective warp that shrinks one edge, creating a receding-into-distance effect.
- `strength` (expr): How many pixels to indent the shrinking edge. 10-35 typical.
- `shrink_edge`: Which edge to shrink: `"top"`, `"bottom"`, `"left"`, or `"right"`. NOT an expression.
```json
{"name": "perspective", "strength": 20, "shrink_edge": "bottom"}
```

**`pan`** — Shift the entire image by pixel offsets. Wraps around (pixels that go off one edge appear on the opposite side).
- `dx` (expr): Horizontal shift in pixels. Positive = shift right.
- `dy` (expr): Vertical shift in pixels. Positive = shift down.
```json
{"name": "pan", "dx": 5, "dy": 0}
```

**`mirror`** — Copy one half of the image onto the other half (flipped). Creates symmetry.
- `mode`: One of `"left_to_right"`, `"right_to_left"`, `"top_to_bottom"`, `"bottom_to_top"`. NOT an expression.
```json
{"name": "mirror", "mode": "left_to_right"}
```

**`kaleidoscope`** — Radial symmetry effect. Maps all angles into repeating wedges with alternating mirroring.
- `segments` (expr): Number of symmetry segments. Must be >= 2. 4-8 typical.
- It always destroys a character, `hold` or not. Use it for scenes where the pattern itself is the point.
```json
{"name": "kaleidoscope", "segments": 6}
```

### Color Transforms

**`hue_shift`** — Rotate all colors around the color wheel by a fixed amount.
- `shift_deg` (expr): Degrees to shift (0-360). Use expressions like `5*n` for progressive rainbow shift.
```json
{"name": "hue_shift", "shift_deg": "5*n"}
```

**`color_channel_offset`** — Shift R, G, B channels independently along the horizontal axis. Creates chromatic aberration / glitch effects.
- `r_offset` (expr): Red channel horizontal shift in pixels.
- `g_offset` (expr): Green channel horizontal shift in pixels.
- `b_offset` (expr): Blue channel horizontal shift in pixels.
```json
{"name": "color_channel_offset", "r_offset": 5, "g_offset": 0, "b_offset": -5}
```

**`contrast_brightness`** — Adjust contrast and brightness.
- `contrast` (expr): Multiplier. 1.0 = no change, >1.0 = more contrast, <1.0 = less.
- `brightness` (expr): Additive offset. 0.0 = no change, positive = brighter, negative = darker.
```json
{"name": "contrast_brightness", "contrast": 1.2, "brightness": 0.05}
```

### Composite Transforms

**`paste_img`** — Blend another image on top of the current frame. The paste image is resized to match frame dimensions, then alpha-blended.
- `img_path`: Absolute path to the image file. NOT an expression.
- `opacity` (expr): Blend factor 0.0-1.0. 0.0 = all original, 1.0 = all paste image.
```json
{"name": "paste_img", "img_path": "/path/to/overlay.png", "opacity": 0.3}
```

**`blend_ref`** — Advanced reference image blending with blend modes, gradient masks, and easing. Superior to `paste_img` for scene transitions where you want AI to create novel content guided by a reference image's layout.
- `img_path`: Absolute path to the reference image. NOT an expression.
- `opacity` (expr): Blend strength 0.0-1.0.
- `blend_mode` (optional): `"normal"` (default), `"overlay"`, `"soft_light"`, `"screen"`, `"multiply"`. Overlay and soft_light preserve base structure while incorporating reference layout — best for guiding diffusion.
- `mask` (optional): Spatial gradient mask. `"uniform"` (default), `"radial"` (center-out), `"horizontal"` (left-to-right), `"vertical"` (top-to-bottom).
- `mask_invert` (optional): `true` to reverse the mask gradient direction. Default `false`.
- `easing` (optional): Easing curve applied to opacity. `"linear"` (default), `"ease_in"`, `"ease_out"`, `"ease_in_out"`.
```json
{"name": "blend_ref", "img_path": "/path/to/scene.png", "opacity": "(n-offset)/30", "blend_mode": "overlay", "easing": "ease_in_out"}
```

### Retro/Stylization

**`pixelate`** — Downscale then upscale with nearest-neighbor interpolation for a blocky pixel-art look.
- `block_size` (expr): Size of each pixel block. 2-4 subtle, 8-16 dramatic.
```json
{"name": "pixelate", "block_size": 8}
```

### Transform Stacking
Transforms apply in the order listed. Common combos:
- `fisheye` + `zoom_in` — distort then zoom (prevents fisheye edge artifacts from accumulating)
- `wave` + `zoom_in` — psychedelic ocean effect
- `squeeze_*` + `zoom_in` — compression with forward motion
- `perspective` + `zoom_in` — 3D depth tunnel
- `hue_shift` + `spiral` — psychedelic color vortex
- `mirror` + `zoom_in` — symmetric tunnel effect

Transform parameters can be expressions, enabling animated transforms (e.g. `"angle": "2 if (n - offset) < 30 else -2"`).

---

## LoRA Usage
- **Style LoRAs** (e.g. PsyAI): strength 1.0-1.1, used across most scenes
- **Detail LoRAs** (e.g. detailer): strength 1.0
- **Thematic LoRAs**: strength 0.4-1.0, changed per scene
- Carry 2-4 LoRAs through multiple scenes for style coherence

---

## Prompt Tips
- The subject first, with weight, then what it wears or does, then the place, then the style: `"(green frog:1.3) character, plaid jacket, playing a golden saxophone, smoky jazz club, psychedelic cartoon, bold ink outlines, vivid neon colors, intricate patterns, highly detailed"`
- Do not write sentences. "a fox street artist spray painting a wall" gives a person in front of a painted fox. An animal with a human job becomes a human. Call it a "character" and list the rest.
- For an animal in a color it does not have, do all three: name the fur (`(fox with teal fur:1.4)`), keep the natural color out of the rest of the prompt, and put it in `neg_prompt` (`(orange fur:1.4), red fur`). Weight alone did nothing.
- One subject per scene, and two named colors at most. With three, SDXL hands them out differently on every draw. That goes for `goal` too: name the subject and the one or two things that make it recognizable.
- Poses and actions, such as juggling, come out by luck. What a character wears, holds or stands in is reliable, so put that into `goal`.
- Close-ups give simple backgrounds
- Keep prompts concise. Rarely exceed 150 tokens.
- Negative prompts are optional but useful for correcting recurring issues (e.g. "blurry, overexposed")

---

## Workflow Design Patterns

### Narrative Arc
Structure workflows as a story with 8-16 scenes. Each scene: 1-100 iterations (typically 30-80). Pacing comes from varying iteration counts and denoise intensity.

### Scene Transition Checklist
1. Change the prompt
2. Check that `morph` is set for the workflow or the scene (Rule 2)
3. Optionally change transforms/LoRAs. Strong `spiral` or `kaleidoscope` can wreck the new subject right after the morph
4. Only for a deliberate cut: a 1-frame emphasis section before the main section (Rule 4)

### Model-Specific Defaults
| Model | denoise_steps | Notes |
|-------|---------------|-------|
| SDXL | 30-45 | Most flexible |
| SD3.5 | 8 | Turbo mode |
| Flux.1D | 5-10 | Fast, beta scheduler |
