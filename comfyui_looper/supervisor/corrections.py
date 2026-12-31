"""What the supervisor may change when a scene goes wrong. The judge picks from this list, never from outside it."""

import json
from dataclasses import dataclass
from typing import Any, Callable, Optional

from image_processing.morph import INSTANT_EFFECTS
from interactive.loop_state import LoopState
from utils.json_spec import serialize_override_value

# These squeeze the picture inward or bend its edges, which lets black in from the sides
EDGE_TRANSFORMS = {'fisheye', 'wave', 'perspective'}
# How much an effect moves the picture. Colors, speeds and patterns are not in here.
AMOUNTS = {'zoom_amt', 'strength', 'angle', 'squeeze_amt', 'fold_amt', 'amplitude', 'dx', 'dy'}

# Values that the judge may set itself, and how far it may go. Beyond that, scenes fall apart.
KNOBS = {
    'hold': (0, 0.45), 'denoise': (0.4, 0.7), 'cfg': (4, 10), 'styles': (0.3, 1.3),
    'zoom': (0, 0.05), 'spiral': (-0.25, 0.25), 'rotate': (-3, 3),
}
MOVEMENTS = {'zoom': ('zoom_in', 'zoom_amt'), 'spiral': ('spiral', 'strength'), 'rotate': ('rotate', 'angle')}
REMOVABLE = 'kaleidoscope', 'mirror', 'fisheye', 'wave', 'perspective', 'elastic', 'ripple', 'spiral', 'rotate'

MAX_DENOISE = 0.95
MORPH = 8       # images over which a new picture replaces the old one, if the workflow does not say
MAX_CFG, MIN_CFG = 12, 1
MAX_PROMPT_LENGTH = 800


@dataclass(frozen=True)
class Correction:
    name: str
    description: str                                            # for the judge
    change_scene: Callable[[LoopState, int], Optional[dict[str, Any]]]     # returns None if there is nothing to change
    new_picture: bool = False                                   # morph into a new picture, instead of going on from the old one


def _scale(value: float | str, factor: float) -> float | str:
    return f'({value}) * {factor}' if isinstance(value, str) else round(value * factor, 4)


def _shift(value: float | str, amount: float, low: float, high: float) -> float | str:
    if isinstance(value, str):
        return f'max({low}, min({high}, ({value}) + {amount}))'
    return round(max(low, min(high, value + amount)), 4)


def _more_denoise(state: LoopState, iter: int):
    denoise = state.find_setting('denoise_amt', iter)
    return None if denoise is None or denoise == MAX_DENOISE else {'denoise_amt': _shift(denoise, 0.1, 0, MAX_DENOISE)}


def _change_cfg(direction: int):
    def change(state: LoopState, iter: int):
        cfg = state.find_setting('cfg', iter)
        if cfg is None:
            return None
        now = _current(state, iter).get('cfg') or 0
        # SDXL runs at about 8, SD3.5 and Flux at 1 to 4, where a whole step would be a lot
        changed = _shift(cfg, direction * (1 if now >= 5 else 0.5), MIN_CFG, MAX_CFG)
        return None if changed == cfg else {'cfg': changed}
    return change


def _change_edges(factor: float):
    def change(state: LoopState, iter: int):
        transforms = state.find_setting('transforms', iter) or []
        if not any(t['name'] in EDGE_TRANSFORMS for t in transforms):
            return None
        if factor == 0:
            return {'transforms': [t for t in transforms if t['name'] not in EDGE_TRANSFORMS]}
        return {'transforms': [
            {**t, 'strength': _scale(t['strength'], factor)} if t['name'] in EDGE_TRANSFORMS else t for t in transforms
        ]}
    return change


def _calmer_effects(state: LoopState, iter: int):
    transforms = state.find_setting('transforms', iter) or []
    calmer = [{name: _scale(value, 0.5) if name in AMOUNTS else value for name, value in t.items()}
              for t in transforms if t['name'] not in INSTANT_EFFECTS]
    return {'transforms': calmer} if calmer != transforms else None


def _lighter_loras(state: LoopState, iter: int):
    loras = state.find_setting('loras', iter)
    return {'loras': [
        {'lora_path': l.lora_path, 'lora_strength': _scale(l.lora_strength, 0.75)} for l in loras
    ]} if loras else None


def _drop_outline(state: LoopState, iter: int):
    return {'canny': None} if state.find_setting('canny', iter) else None


CORRECTIONS = {c.name: c for c in [
    Correction('fresh_start', 'Draw the scene anew and morph into that picture. For a picture that is blank or stuck.',
               lambda state, iter: {}, new_picture=True),
    Correction('more_change', 'Let every image differ more from the one before. For a picture that keeps fading or is stuck.',
               _more_denoise),
    Correction('rewrite_prompt', 'Reword the prompt so that the subject of the goal stands out, draw the scene anew and '
               'morph into that picture. For a lost subject. Needs new_prompt.', lambda state, iter: {}, new_picture=True),
    Correction('calmer_effects', 'Halve all movement, such as zoom, spiral and rotation, and drop kaleidoscope and mirror. For a '
               'subject that was there and then got twisted, folded or enlarged until it was lost.', _calmer_effects),
    Correction('stronger_prompt', 'Make the model follow the prompt more closely.', _change_cfg(1)),
    Correction('weaker_prompt', 'Make the model follow the prompt less closely. For harsh, burnt or noisy pictures.', _change_cfg(-1)),
    Correction('drop_outline', 'Stop copying the outlines of the image before, draw the scene anew and morph into that '
               'picture. For a scene that cannot let go of old shapes.', _drop_outline, new_picture=True),
    Correction('lighter_styles', 'Use the style add-ons (LoRAs) at three quarters of their strength. For a style that '
               'drowns the subject, or for harsh pictures.', _lighter_loras),
    Correction('softer_edges', 'Halve the effects that pull black in from the edges.', _change_edges(0.5)),
    Correction('no_edge_effects', 'Remove the effects that pull black in from the edges.', _change_edges(0)),
]}

# What to try for each problem if the judge's own choice is not possible, best first
LADDERS = {
    'blank': ['fresh_start', 'more_change', 'stronger_prompt'],
    'dark_edges': ['softer_edges', 'no_edge_effects', 'fresh_start'],
    'lost_subject': ['rewrite_prompt', 'calmer_effects', 'drop_outline', 'stronger_prompt', 'fresh_start'],
    'harsh': ['weaker_prompt', 'lighter_styles', 'fresh_start'],
}


def _current(state: LoopState, iter: int) -> dict[str, Any]:
    """The settings of one image, all worked out."""
    return json.loads(state.get_settings(iter) or '{}')


def _morph(state: LoopState, iter: int) -> dict[str, int]:
    """Replace the picture without a cut."""
    if iter == 0 and not state.has_input_image():
        return {}       # drawn from nothing anyway
    return {'morph': state.get_morph_length(iter) or MORPH}


def tune(state: LoopState, iter: int, wanted: dict[str, Any], so_far: dict[str, Any]) -> dict[str, Any]:
    """
    Turn the values that the judge wants into changes to a scene, on top of the changes made to it
    so far. Leaves out everything that would stay the same, and keeps the values within bounds.
    """
    now = lambda name: so_far[name] if name in so_far else serialize_override_value(state.get_written_setting(name, iter))
    amounts = {name: round(min(max(wanted[name], low), high), 3)
               for name, (low, high) in KNOBS.items() if isinstance(wanted.get(name), (int, float))}
    changes = {setting: amounts[name] for name, setting in (('hold', 'hold'), ('denoise', 'denoise_amt'), ('cfg', 'cfg')) if name in amounts}

    effects = [dict(t) for t in now('transforms') or [] if t['name'] not in (wanted.get('drop_effects') or [])]
    for name, (effect, amount) in MOVEMENTS.items():
        if name not in amounts:
            continue
        there = [t for t in effects if t['name'].startswith(effect)]     # zoom_in_left and so on keep their direction
        if amounts[name] == 0:
            effects = [t for t in effects if t not in there]
        elif there:
            there[0][amount] = amounts[name]
        else:
            effects.append({'name': effect, amount: amounts[name]})
    changes['transforms'] = effects

    if 'styles' in amounts:
        changes['loras'] = [{**l, 'lora_strength': _scale(l['lora_strength'], amounts['styles'])} for l in now('loras') or []]
    changes.update(reword(state, iter, wanted))
    return {name: value for name, value in changes.items() if value != (now(name) or ([] if isinstance(value, list) else None))}


def reword(state: LoopState, iter: int, wanted: dict[str, Any]) -> dict[str, str]:
    """The judge's new prompt, and what should not be in the picture, in front of what the workflow avoids anyway."""
    changes = {}
    if is_usable(wanted.get('prompt')):
        changes['prompt'] = wanted['prompt'].strip()
    if is_usable(wanted.get('avoid')):
        changes['neg_prompt'] = ', '.join(filter(None, [wanted['avoid'].strip(' ,'), state.get_written_setting('neg_prompt', iter)]))
    return changes


def is_usable(prompt: Any) -> bool:
    return isinstance(prompt, str) and 3 <= len(prompt.strip()) <= MAX_PROMPT_LENGTH


def plan(name: str, state: LoopState, iter: int, new_prompt: Optional[str] = None) -> Optional[dict[str, Any]]:
    """
    What a correction would change from this iteration to the end of its scene, in the form in which
    it would be sent to the server, so that it is checked like any other change. Returns None if it
    cannot do anything here.
    """
    correction = CORRECTIONS[name]
    scene = correction.change_scene(state, iter)
    if name == 'rewrite_prompt':
        scene = {'prompt': new_prompt.strip()} if is_usable(new_prompt) else None
    if scene is None:
        return None
    return {**scene, **_morph(state, iter)} if correction.new_picture else scene


def choose(wanted: Optional[str], problem: str, state: LoopState, iter: int, new_prompt: Optional[str],
           tried: list[str]) -> tuple[str, dict[str, Any]]:
    """The judge's choice if it is possible and new, else the next best thing for the problem."""
    for name in [wanted, *LADDERS.get(problem, []), *CORRECTIONS]:
        if name in CORRECTIONS and name not in tried:
            changes = plan(name, state, iter, new_prompt)
            if changes is not None:
                return name, changes
    return 'fresh_start', plan('fresh_start', state, iter)
