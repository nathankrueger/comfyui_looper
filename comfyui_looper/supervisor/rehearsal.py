"""
Tunes a workflow before the long run, scene by scene. First the judge gets to see the picture that
the scene grows out of, and has it drawn again until it is right. Then the scene is played in short:
the way into it and a few images more. The judge scores that and sets better values. The best attempt
goes into a new workflow file, together with its picture.
"""

import json
import logging
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from interactive.loop_state import OVERRIDE_FIELDS, LoopState
from supervisor.corrections import KNOBS, REMOVABLE, tune
from supervisor.judge import Judge, make_sheet
from supervisor.supervisor import CHECKS, FLAWS, GUIDE, FirstLook, Look, Options, Supervisor, checked_goal
from utils.image_store import ImageStore
from utils.json_spec import SettingsManager, serialize_override_value
from utils.util import PROJECT_ROOT, get_loop_img_filename

logger = logging.getLogger(__name__)

USER_WORKFLOWS = PROJECT_ROOT / 'data' / 'user'

IMAGES_AFTER_MORPH = 12     # decay shows after about this many
SHEET_IMAGES = 6
MIN_IMAGES = 6              # shorter scenes are cuts or flashes, with nothing to tune
GOOD = {'goal': 8, 'health': 8, 'beauty': 8}    # a scene that has all of these is ready

INSTRUCTIONS = """You tune the scenes of a psychedelic looping animation until each one is stunning. Each frame is made by feeding the previous frame back through an image model (SDXL), so problems compound.
Distortion, wild colors and surreal detail are WANTED. Score the latest frames from 0 to 10:
- goal_match: is the scene goal's main subject there, whole and unmistakable?
{flaws}
- image_health: is the frame full of crisp detail and different colors? Large plain areas, one color taking over, blur, or black edges cost points.
- beauty: would people stop scrolling for this? Striking composition, rich setting, clean lines, and something new happening from frame to frame. 5 is ordinary, 8 is excellent, 10 is rare.
Be strict: a scene that merely works is a 5 or 6. Then say what to change, so that the next attempt is better. Use null for everything that should stay as it is.
new_picture: true if the scene needs another picture to begin with. A new prompt always gets one.
styles: how strong the style add-ons (LoRAs) are, where 1 is as now.
prompt: the complete new prompt, at most 60 words.
avoid: a few words for what must not be in the picture, such as "(orange fur:1.4), red fur".

""".replace('{flaws}', FLAWS) + GUIDE

_score = {'type': 'integer', 'minimum': 0, 'maximum': 10}
SCHEMA = {
    'type': 'object', 'additionalProperties': False,
    'required': ['sees', 'traits', 'flaws', 'goal_match', 'image_health', 'beauty', 'weakest', 'why', *KNOBS, 'drop_effects', 'new_picture', 'prompt', 'avoid'],
    'properties': {
        'sees': {'type': 'string', 'maxLength': 300},
        **CHECKS,
        'goal_match': _score, 'image_health': _score, 'beauty': _score,
        'weakest': {'type': 'string', 'maxLength': 200},
        'why': {'type': 'string', 'maxLength': 300},
        **{name: {'type': ['number', 'null']} for name in KNOBS},
        'drop_effects': {'type': 'array', 'items': {'enum': list(REMOVABLE)}},
        'new_picture': {'type': 'boolean'},
        'prompt': {'type': ['string', 'null'], 'maxLength': 700},
        'avoid': {'type': ['string', 'null'], 'maxLength': 120},
    },
}



def _read(json_file: str) -> dict[str, Any]:
    """A workflow file exactly as written, without the comments and without the changes of a run."""
    with open(json_file, 'r', encoding='utf-8') as f:
        workflow = json.loads(''.join(line for line in f if not line.strip().startswith('//')))
    return {name: value for name, value in workflow.items() if name not in OVERRIDE_FIELDS}


def shorten(json_file: str, folder: str, morph: Optional[int] = None) -> str:
    """Write a version of a workflow with short scenes into the folder of its rehearsal. Returns its path."""
    workflow = _read(json_file)
    for scene in workflow['all_settings']:
        way_in = next((length for length in (scene.get('morph'), morph, workflow.get('morph')) if length is not None), 0)
        scene['loop_iterations'] = min(scene.get('loop_iterations', 1), way_in + IMAGES_AFTER_MORPH)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, os.path.basename(json_file))
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(workflow, f, indent=4)
    return path


def apply_results(json_file: str, results: dict[int, dict[str, Any]], name: str) -> str:
    """
    Write a copy of a workflow with what was found for each scene, by scene number. The pictures are
    copied too, since the rehearsal may be deleted. Returns the path of the new workflow.
    """
    workflow = _read(json_file)
    scenes, sm = workflow['all_settings'], SettingsManager(json_file, {})
    # A scene passes its settings on to the next. What was found for one is only meant for that one.
    changed = {setting for changes in results.values() for setting in changes if setting != 'picture'}
    for scene, section in zip(scenes, sm.workflow.all_settings):
        for setting in changed - set(scene):
            scene[setting] = serialize_override_value(sm.find_setting(setting, section.offset))

    number = 1
    while (path := USER_WORKFLOWS / f"{name}{'' if number == 1 else f'_{number}'}.json").exists():
        number += 1
    pictures = USER_WORKFLOWS / 'pictures' / path.stem
    pictures.mkdir(parents=True, exist_ok=True)
    for i, changes in results.items():
        scenes[i].update(changes)
        kept = pictures / f'scene_{i + 1:02}.png'
        shutil.copyfile(changes['picture'], kept)
        scenes[i]['picture'] = str(kept.relative_to(PROJECT_ROOT) if kept.is_relative_to(PROJECT_ROOT) else kept)
    path.write_text(json.dumps(workflow, indent=4), encoding='utf-8')
    return str(path)


@dataclass
class Version:
    """One attempt at a scene."""
    look: Look
    changes: dict[str, Any]     # to the scene as written
    picture: Optional[str]
    replaced_by: Optional[int] = None   # which of our restarts moved its images away

    @property
    def worth(self) -> tuple[bool, int]:
        scores = self.look.scores
        return scores['goal'] >= GOOD['goal'] - 2, sum(scores.values()) + scores['beauty']


@dataclass
class Scene(FirstLook):
    versions: list[Version] = field(default_factory=list)
    done: bool = False


class Rehearsal(Supervisor):
    """Plays the part of the supervisor in a run of a shortened workflow."""

    REHEARSAL = True

    def __init__(self, state: LoopState, image_store: ImageStore, judge: Judge, json_file: str):
        self._json_file = json_file
        self.result: Optional[str] = None       # the new workflow
        super().__init__(state, image_store, judge)
        self._options = Options(every=self._options.every, then='continue')

    def _new_scene(self) -> Scene:
        return Scene()

    def _is_due(self, image: int, first: int, last: int) -> bool:
        scene = self._scene(first)
        if scene.done or last - first + 1 < MIN_IMAGES:
            return False
        return image == last or (image == first and not scene.approved)

    def _ask(self, image: int, first: int, last: int, cancelled: Callable[[], bool]) -> Look:
        self._judge.acquire(cancelled)
        return self._ask_about_picture(first, cancelled) if image == first else self._ask_about_scene(image, first, last, cancelled)

    def _ask_about_scene(self, image: int, first: int, last: int, cancelled: Callable[[], bool]) -> Look:
        numbers = sorted({round(first + (last - first) * i / (SHEET_IMAGES - 1)) for i in range(SHEET_IMAGES)})
        sheet = make_sheet([(i, self._images.read_image(get_loop_img_filename(i))) for i in numbers])
        morph = self._state.get_morph_length(first - 1) if first > 1 else 0
        way_in = f'Frames {first} to {first + morph - 1} are the way from the scene before, so do not blame them for it. ' if morph else ''
        answer = self._judge.ask(
            INSTRUCTIONS, sheet,
            f'Scene goal: {self._goal_of(first)}\nThe sheet shows frames {numbers} in order, left to right then down. {way_in}'
            f'The latest is #{image}.\n{self._describe_settings(image)}{self._describe_versions(first)}', SCHEMA, cancelled)
        return Look(checked_goal(answer), answer['image_health'], answer['sees'], why=answer['why'],
                    beauty=answer['beauty'], weakest=answer['weakest'], settings=answer)

    def _describe_versions(self, first: int) -> str:
        lines = [f"Attempt {i}: goal {v.look.goal}, health {v.look.health}, beauty {v.look.beauty}, "
                 f"with {json.dumps({k: c for k, c in v.changes.items() if k not in ('picture', 'transforms', 'loras')})}. Weakest: {v.look.weakest}"
                 for i, v in enumerate(self._scenes[first].versions, start=1)]
        return ('Earlier attempts at this scene:\n' + '\n'.join(lines)
                + '\nIf the best of them is better than this one, your changes are made to that one instead.\n' if lines else '')

    def _decide(self, image: int, first: int, last: int, look: Look) -> bool:
        scene = self._scenes[first]
        if image == first:
            return self._choose_picture(first, scene, look)
        scene.versions.append(Version(look, self._pending or {}, self._get_picture(first, last)))
        self._pending = None

        ready = all(look.scores[name] >= enough for name, enough in GOOD.items())
        if ready or len(scene.versions) > self._options.tries or not self._try_changes(first, scene, look):
            return self._settle(first, scene)
        return True

    def _try_changes(self, first: int, scene: Scene, look: Look) -> bool:
        """Play the scene again with what the judge wants, on top of the best attempt. Returns False if that is not possible."""
        best = max(scene.versions, key=lambda v: v.worth)
        wanted = tune(self._state, first - 1, look.settings, best.changes)
        redraw = look.settings['new_picture'] or 'prompt' in wanted or 'neg_prompt' in wanted
        if not wanted and not redraw:
            return False
        if redraw:
            scene.pictures, scene.approved = [], False
        scene.versions[-1].replaced_by = len(self._get_restarts())
        summary = ', '.join(_summarize(name, value) for name, value in wanted.items()) or 'another picture'
        return self._play(first, {**best.changes, **wanted}, None if redraw else best.picture,
                          f'Try {len(scene.versions)} of {self._options.tries}: {summary}. {look.why}')

    def _settle(self, first: int, scene: Scene) -> bool:
        """Go on to the next scene with the best attempt."""
        scene.done = True
        best = max(scene.versions, key=lambda v: v.worth)
        scores = best.look.scores
        self._state.events.add('settled', image=first, by=self._name, **scores,
                               reason=f"Attempt {scene.versions.index(best) + 1} of {len(scene.versions)}: {best.look.sees}")
        self._show('watching')
        restoring = best.replaced_by is not None and self._state.request_restore(
            self._get_restarts()[best.replaced_by]['take'], if_revision=self._revision, by=self._name)
        if restoring:
            self._revision = self._state.get_revision()
        return restoring

    def close(self):
        """Called when the run is over, or when the rehearsal is stopped before that."""
        super().close()
        if self.result is None and self._state.get_latest_image_index() == self._state.get_total_iterations():
            try:
                self._write_result()
            except Exception as e:      # the run itself is fine
                logger.exception("Could not write the tuned workflow")
                self._state.events.add('problem', message=f'The tuned workflow could not be written: {e or type(e).__name__}')

    def _write_result(self):
        sm = self._state.get_settings_manager()
        results = {}
        for first, scene in self._scenes.items():
            if not scene.versions:
                continue        # nobody was there to look at it, so it stays as it is
            best = max(scene.versions, key=lambda v: v.worth)
            results[sm.get_loopsettings_for_iter(first - 1)[0]] = {
                **{name: serialize_override_value(value) for name, value in best.changes.items()}, 'picture': best.picture}
        if not results:
            return
        self.result = apply_results(self._json_file, results, Path(self._json_file).stem + '_tuned')
        self._state.events.add('rehearsed', path=self.result, by=self._name)


def _summarize(name: str, value: Any) -> str:
    if name in ('prompt', 'neg_prompt'):
        return 'new prompt' if name == 'prompt' else 'avoid more'
    if name == 'transforms':
        return 'effects ' + (', '.join(f"{t['name']} {next((v for k, v in t.items() if k != 'name'), '')}" for t in value) or 'off')
    if name == 'loras':
        return 'styles ' + ', '.join(str(l['lora_strength']) for l in value)
    return f"{name.replace('_amt', '')} {value}"
