"""
Watches a run through the eyes of a vision model. When a scene collapses or loses its subject, it
goes back to where the scene was still good, changes something and tries again.

The judge only scores and suggests. What to do about it is decided here, by fixed rules.
"""

import json
import logging
import threading
from pathlib import Path
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Optional

import numpy as np
import requests
from PIL import Image

from interactive.loop_state import LoopState
from supervisor.corrections import CORRECTIONS, choose, reword
from supervisor.judge import Cancelled, Judge, JudgeError, make_look_sheet
from utils.image_store import ImageStore
from utils.json_spec import OverrideError, parse_overrides
from utils.util import get_loop_img_filename

logger = logging.getLogger(__name__)

# Scores are 0 to 10. These come from 24 labelled images, see docs/ai-supervision.md.
GOAL_LOST = 4
HEALTH_LOST = 5
GOAL_RECOVERED = 6      # a correction has worked
GOAL_GOOD = 7           # good enough to go back to, if there is a choice

EVERY_SHARING, EVERY_TAKING_TURNS = 15, 25     # a check costs about 6 or 25 seconds
SETTLING_IMAGES = 15    # a new scene still looks like the last one at first
RECHECK_AFTER = 6       # images to make before judging a correction
REDRAW_LIMIT = 2        # times the length of a scene that may be drawn again to correct it
RETRY_AFTER = 5         # images to make before asking again if there was no answer
SHEET_IMAGES, SHEET_STEP = 6, 2
CLOSE_UP_SIZE = 768
PICTURES = 4                # to draw for a scene before settling for the best of them
PICTURE_GOOD = 8            # goal and beauty of a picture that needs no other
MIN_IMAGES = 6              # shorter scenes are cuts or flashes, with nothing to judge

# Detail is the entropy of the gray picture, in bits. In two recorded runs it was 5.7 or more in
# every healthy image, and under 5.2 in white blobs and featureless surfaces.
MIN_DETAIL = 5.2
MAX_BLACK = 0.3         # share of the picture that is plain black
FURTHER_LOSS = 0.6, 0.15    # of detail, and gain of black, that is worth another look after the judge did not mind

# What the judge should know about tuning a loop. Keep it short: it goes along with every request.
GUIDE = (Path(__file__).parent / 'guide.md').read_text(encoding='utf-8')

# Asked only "does it match?", the judge saw yellow hair, wrote it down, and gave a blue-haired goal 8.
# So it first goes through what the goal names, and the flaws, and the score cannot be above what that leaves.
CHECKS = {
    'traits': {'type': 'array', 'maxItems': 6, 'items': {
        'type': 'object', 'additionalProperties': False, 'required': ['goal_says', 'image_shows', 'same'],
        'properties': {'goal_says': {'type': 'string', 'maxLength': 60}, 'image_shows': {'type': 'string', 'maxLength': 60},
                       'same': {'type': 'boolean'}}}},
    'flaws': {'type': 'array', 'maxItems': 6, 'items': {
        'type': 'object', 'additionalProperties': False, 'required': ['flaw', 'serious'],
        'properties': {'flaw': {'type': 'string', 'maxLength': 100}, 'serious': {'type': 'boolean'}}}},
}
CHECKS_TEXT = """Before scoring, fill in traits: each thing the goal names about the subject (who it is, its colors, its hair, what it wears, holds or does), what the image shows instead, and whether that is the same. Then list every flaw you see in flaws, or none. A flaw is serious if a viewer would notice it at once and find the character wrong or ugly. Psychedelic distortion of hands, props or the background is wanted and not serious."""


def checked_goal(answer: dict[str, Any]) -> int:
    """The judge's goal score, but no higher than its own list of differences and flaws allows."""
    wrong = (sum(1 for t in answer.get('traits') or [] if not t.get('same'))
             + sum(1 for f in answer.get('flaws') or [] if f.get('serious')))
    return min(answer['goal_match'], 10 - 2 * wrong, *([5] if wrong >= 2 else []))


# What a person notices at once, and a judge that only asks "is it there?" does not.
FLAWS = """Look closely at every character. These flaws are serious. Each costs goal_match 2 points, and two of them mean at most 5:
- a face with extra eyes, extra pupils, a smeared or melted face, or a misshapen baby or child
- the character turned away, seen from behind or only in profile, when the goal does not ask for that
- the character's defining colors or hair wrong (a blue-haired character with yellow hair), or one character looking like another
- missing clothes the character always wears, extra or missing limbs and fingers, a prop that is broken or unreadable (a skateboard without its wheels)
""" + '\n' + CHECKS_TEXT

PICTURE_INSTRUCTIONS = """You choose the pictures for a psychedelic animated show. Each scene grows out of one picture, which an image model (SDXL) draws from a prompt. What is not in that picture will not appear later, so it has to be right, and stunning.
Distortion, wild colors and surreal detail are WANTED. Score the picture from 0 to 10:
- goal_match: is everything there that the goal names? The subject counts most: a wrong one costs everything, and its wrong color 3 points. A missing thing costs 2 points. A thing in the wrong color costs 1.
{flaws}
- beauty: would people stop scrolling for this? Striking composition, rich setting, clean lines. 5 is ordinary, 8 is excellent, 10 is rare.
If either is under 8, write the complete new prompt, at most 60 words, that fixes what is wrong: move what is missing toward the front and give it weight, like (big orange headphones:1.3), and drop what gets in its way. Use null if the prompt is right and only the draw was unlucky.
avoid: a few words for what must not be in the picture, such as "(orange fur:1.4), red fur". It is added to what is avoided anyway. Use null if nothing is in the way.

""".replace('{flaws}', FLAWS) + GUIDE

LOOK_INSTRUCTIONS = """You supervise a psychedelic looping animation. Each frame is made by feeding the previous frame back through an image model, so problems compound.
Distortion, wild colors, morphing and surreal detail are WANTED. Judge only two things:
1. image_health: is the frame still rich in detail, or collapsing toward blank areas, a flat color, a formless blob, black borders creeping in, or noise?
2. goal_match: can a viewer still recognize the scene goal's main subject, and does it look right?
Both are scores from 0 (not at all) to 10 (perfectly). The first few frames after a scene starts may still look like the previous scene.
""" + FLAWS

LOOK_SCHEMA = {
    'type': 'object', 'additionalProperties': False,
    'required': ['sees', 'traits', 'flaws', 'goal_match', 'image_health', 'trend'],
    'properties': {
        'sees': {'type': 'string', 'maxLength': 300},
        **CHECKS,
        'goal_match': {'type': 'integer', 'minimum': 0, 'maximum': 10},
        'image_health': {'type': 'integer', 'minimum': 0, 'maximum': 10},
        'trend': {'enum': ['improving', 'steady', 'degrading']},
    },
}

ADVICE_INSTRUCTIONS = LOOK_INSTRUCTIONS + """

This frame seems to have gone wrong. Look again, on its own and larger, and score it afresh. Then choose the one correction that is most likely to bring the scene's goal back. The scene is made again from the last good frame with that correction.
Corrections:
{corrections}
new_prompt is only for rewrite_prompt: the complete new prompt, at most 60 words. Keep names and unusual words exactly as they are, since they may switch on a style. Drop words that compete with the goal. To make words count more, put them in brackets with a number, like (red dragon:1.3). The style should stay psychedelic."""

_score = {'type': 'integer', 'minimum': 0, 'maximum': 10}
PICTURE_SCHEMA = {
    'type': 'object', 'additionalProperties': False,
    'required': ['sees', 'traits', 'flaws', 'wrong_or_missing', 'goal_match', 'beauty', 'why', 'prompt', 'avoid'],
    'properties': {
        'sees': {'type': 'string', 'maxLength': 300},
        **CHECKS,
        'wrong_or_missing': {'type': 'string', 'maxLength': 200},
        'goal_match': _score, 'beauty': _score,
        'why': {'type': 'string', 'maxLength': 300},
        'prompt': {'type': ['string', 'null'], 'maxLength': 700},
        'avoid': {'type': ['string', 'null'], 'maxLength': 120},
    },
}

PROBLEMS = ['none', 'blank', 'dark_edges', 'lost_subject', 'harsh']


@dataclass
class Options:
    every: int = EVERY_SHARING      # images between checks
    tries: int = 3                  # corrections to try before giving up on a scene
    then: str = 'pause'             # after that: 'pause' and wait for the user, or 'continue' with the best attempt
    first_look: bool = True         # judge the picture that each scene grows out of, and have it drawn again until it is right

    def __post_init__(self):
        if not isinstance(self.first_look, bool):
            raise ValueError("first_look must be true or false")
        for name, low, high in (('every', 3, 1000), ('tries', 1, 10)):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
                raise ValueError(f"{name} must be a whole number from {low} to {high}")
        if self.then not in ('pause', 'continue'):
            raise ValueError("then must be pause or continue")


@dataclass
class Look:
    """What the judge said about an image."""
    goal: int
    health: Optional[int]       # None for a single picture, which cannot decay
    sees: str
    problem: str = 'none'
    correction: Optional[str] = None
    new_prompt: Optional[str] = None
    why: str = ''
    beauty: Optional[int] = None        # these three only in a rehearsal
    weakest: str = ''
    settings: dict[str, Any] = field(default_factory=dict)

    @property
    def scores(self) -> dict[str, int]:
        return {name: getattr(self, name) for name in ('goal', 'health', 'beauty') if getattr(self, name) is not None}

    def is_lost(self, settled: bool) -> bool:
        return self.health <= HEALTH_LOST or (settled and self.goal <= GOAL_LOST)


@dataclass
class Picture:
    """One picture that was drawn for a scene."""
    look: Look
    path: str
    words: dict[str, str]       # what it was drawn from, as changes to the scene, or nothing

    @property
    def worth(self) -> int:
        return 2 * self.look.goal + self.look.beauty


@dataclass
class FirstLook:
    """The pictures drawn for a scene to begin with."""
    pictures: list[Picture] = field(default_factory=list)
    approved: bool = False                                      # one of them


@dataclass
class Attempt:
    name: str                   # of the correction
    goal: int = 0
    health: int = 0
    take: Optional[int] = None  # where its images are, once they have been replaced

    @property
    def worth(self) -> tuple[bool, int]:
        """For comparing attempts. A collapsed picture is no use, however well its rest shows the goal."""
        return self.health > HEALTH_LOST, self.goal


@dataclass
class Incident:
    """A scene that went wrong, from the first bad score until it is good again or given up."""
    image: int                  # the first image to make again
    last: int                   # the last image of the scene
    overrides: dict[str, dict]  # the changes in force before it. Every attempt starts from these.
    attempts: list[Attempt]     # the first is the scene as it was
    recheck_at: int = 0

    @property
    def tries(self) -> int:
        return len(self.attempts) - 1


def measure(image: Image.Image) -> tuple[float, float]:
    """The detail in a picture, and how much of it is plain black. Takes a few milliseconds."""
    gray = np.asarray(image.convert('L').resize((256, 256), Image.Resampling.BOX))
    shares = np.bincount(gray.ravel(), minlength=256) / gray.size
    shares = shares[shares > 0]
    tiles = gray.reshape(8, 32, 8, 32).transpose(0, 2, 1, 3).reshape(64, -1)
    black = (tiles.mean(1) < 16) & (tiles.std(1) < 6)
    return float(-(shares * np.log2(shares)).sum()), float(black.mean())


def scores_in(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The scores of the images that are in the run now, worked out from everything that happened to it."""
    scores, takes = {}, {}
    for e in events:
        if e['event'] == 'check':
            scores[e['image']] = {name: e.get(name) for name in ('image', 'goal', 'health', 'beauty', 'sees')}
        elif e['event'] in ('restart', 'restore'):
            takes[e.get('take')] = {i: s for i, s in scores.items() if i >= e['image']}
            scores = {i: s for i, s in scores.items() if i < e['image']}
            if e['event'] == 'restore':
                scores.update(takes.get(e['restored'], {}))
    return [scores[i] for i in sorted(scores)]


class Supervisor:
    """
    The loop calls review() between images. Everything else may be called from any thread.

    A person always wins. If anyone else changes settings or makes images again, the supervisor
    stands by until it is told to go on.
    """

    REHEARSAL = False

    def __init__(self, state: LoopState, image_store: ImageStore, judge: Judge):
        self._state = state
        self._images = image_store
        self._judge = judge
        self._name = judge.config.name
        self._lock = threading.Lock()
        self._on = False
        self._options = Options(every=EVERY_SHARING if judge.share else EVERY_TAKING_TURNS)
        self._status = 'off'
        self._detail = ''
        self._visit: Optional[threading.Thread] = None
        self._forget()

    def _forget(self):
        """Start afresh, taking the run as it is now."""
        self._revision = self._state.get_revision()
        self._incident: Optional[Incident] = None
        self._redrawn: dict[int, int] = {}          # images made again, by the first image of the scene
        self._tried: dict[int, list[str]] = {}      # corrections, likewise. What helped before did not last.
        self._given_up: Optional[int] = None        # the first image of the scene that is left as it is
        self._pause_after_restore = ''
        self._accepted = 0, 0.0, 0.0                # a scene, and the detail and black that the judge did not mind in it
        self._no_answer_until = 0
        self._scenes: dict[int, FirstLook] = {}                 # by the first image
        self._pending: Optional[dict[str, Any]] = None          # the changes of the attempt being made

    def _new_scene(self) -> FirstLook:
        return FirstLook()

    def _scene(self, first: int) -> FirstLook:
        return self._scenes.setdefault(first, self._new_scene())

    def _wants_first_look(self, image: int, first: int, last: int) -> bool:
        return (self._options.first_look and image == first and last - first + 1 >= MIN_IMAGES
                and not self._scene(first).approved and self._given_up != first)

    # --- For the user ---

    def start(self, options: Optional[Options] = None, **who):
        """Begin, or go on after standing by. Also used to change the options."""
        with self._lock:
            self._options = options or self._options
            standing_by = self._revision != self._state.get_revision()
            if not self._on or standing_by or self._status == 'waiting':
                self._forget()
                self._set_status('watching')
            self._on = True
            chosen = asdict(self._options)
        self._state.events.add('supervise', on=True, **chosen, **who)

    def stop(self, **who):
        with self._lock:
            was_on, self._on = self._on, False
            self._set_status('off')
        if was_on:
            self._state.events.add('supervise', on=False, **who)
            threading.Thread(target=self.close, daemon=True).start()

    def with_defaults(self, options: dict[str, Any]) -> Options:
        """Options that leave out what should stay as it is. Raises ValueError if they make no sense."""
        unknown = set(options) - set(Options.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown option {', '.join(sorted(unknown))}")
        return replace(self._options, **options)

    def continue_from_log(self):
        """Go on supervising a run that was being supervised when it was stopped."""
        last = next((e for e in reversed(self._state.events.get()) if e['event'] == 'supervise'), None)
        if last and last['on']:
            self._options = self.with_defaults({name: last[name] for name in Options.__dataclass_fields__ if name in last})
            self._on = True
            self._show('watching')

    def describe(self) -> dict[str, Any]:
        """Everything the control page shows."""
        with self._lock:
            standing_by = self._on and self._status != 'off' and self._revision != self._state.get_revision()
            return {
                'name': self._name,
                'on': self._on,
                'rehearsal': self.REHEARSAL,
                'status': 'standing_by' if standing_by else self._status,
                'detail': '' if standing_by else self._detail,
                **asdict(self._options),
                'scores': scores_in(self._state.events.get()),
            }

    def close(self):
        """Give the card back, once the judge is not needed any more."""
        self._wait_for_visit()
        try:
            self._judge.release(for_good=True)
        except Exception as e:
            logger.warning("Could not unload the judge: %s", e)

    def _set_status(self, status: str, detail: str = ''):
        self._status, self._detail = status, detail

    def _show(self, status: str, detail: str = ''):
        with self._lock:
            if self._on:
                self._set_status(status, detail)

    # --- For the loop ---

    def review(self, image: int) -> bool:
        """
        Look at the newest image, if it is time to, and act on it. Returns True if the loop has
        something new to do before it makes another image. Never raises: a run must not end
        because of its supervisor.
        """
        try:
            return self._review(image)
        except Exception as e:
            logger.exception("The supervisor failed")
            self._no_answer(image, f'internal error: {e or type(e).__name__}')
            return False

    def _review(self, image: int) -> bool:
        # An answer that nobody waited for may still be on its way out of the card
        self._wait_for_visit()
        if not self._on or image < 1 or self._state.get_revision() != self._revision:
            return False

        if self._pause_after_restore:
            message, self._pause_after_restore = self._pause_after_restore, ''
            return self._pause(image, message)

        first, last = self._state.get_scene_range(image - 1)
        if self._incident and image > self._incident.last:
            self._incident = None       # made it to the next scene without an answer
        if self._status == 'waiting':
            self._show('watching')      # the user has resumed
        if not self._is_due(image, first, last):
            return False

        try:
            look = self._visit_judge(image, first, last)
        except Cancelled:
            self._show('watching')
            return True                 # the loop handles the command, and then calls again
        except (JudgeError, requests.RequestException, OSError) as e:
            self._no_answer(image, str(e) if isinstance(e, JudgeError) else f'cannot reach the server ({type(e).__name__})')
            return False

        self._no_answer_until = 0
        self._state.events.add('check', image=image, **look.scores, sees=look.sees, by=self._name)
        self._show('watching')
        return self._decide(image, first, last, look)

    def _is_due(self, image: int, first: int, last: int) -> bool:
        scores = scores_in(self._state.events.get())
        checked = scores[-1]['image'] if scores else 0
        if image <= checked:
            return False
        if image < self._no_answer_until and image != last:
            return False
        if self._wants_first_look(image, first, last):
            return True
        if self._incident:
            return image >= self._incident.recheck_at
        if image == last:
            # The next scene starts from this image. Not worth it right after a good score, though.
            return image - checked > 2 or not scores or scores[-1]['goal'] <= GOAL_LOST
        every = self._options.every
        if checked >= first and scores[-1]['goal'] < GOAL_RECOVERED and self._given_up != first:
            every = min(every, RECHECK_AFTER)       # it may be slipping
        if image - max(checked, first - 1) >= every:
            return True
        return self._looks_empty(image, first)

    def _looks_empty(self, image: int, first: int) -> bool:
        """Whether there is suspiciously little in a picture. Costs nothing, so every image is checked."""
        detail, black = measure(self._images.read_image(get_loop_img_filename(image)))
        scene, accepted_detail, accepted_black = self._accepted
        if scene != first:
            return detail < MIN_DETAIL or black > MAX_BLACK
        return (detail < min(MIN_DETAIL, accepted_detail - FURTHER_LOSS[0])
                or black > max(MAX_BLACK, accepted_black + FURTHER_LOSS[1]))

    # --- Asking the judge ---

    def _visit_judge(self, image: int, first: int, last: int) -> Look:
        """
        Ask about an image on a thread of its own, so that a stop, pause or restart does not have
        to wait for the answer. Raises Cancelled if one comes in.
        """
        cancelled = threading.Event()
        result: dict[str, Any] = {}

        def visit():
            try:
                try:
                    result['look'] = self._ask(image, first, last, cancelled.is_set)
                finally:
                    self._judge.release()
            except BaseException as e:
                result.setdefault('error', e)

        self._show('judging', f'image {image}')
        self._visit = threading.Thread(target=visit, daemon=True)
        self._visit.start()
        while self._visit.is_alive():
            self._visit.join(0.05)
            if self._state.has_pending_command() or not self._on:
                cancelled.set()
                raise Cancelled()
        # An answer is still good if only giving the card back went wrong
        if 'look' in result:
            return result['look']
        raise result['error']

    def _wait_for_visit(self):
        if self._visit is not None and self._visit is not threading.current_thread():
            self._visit.join(30)

    def _ask(self, image: int, first: int, last: int, cancelled: Callable[[], bool]) -> Look:
        """Score an image. If it looks lost, look closer and ask what to do, all in one visit."""
        self._judge.acquire(cancelled)
        if self._wants_first_look(image, first, last):
            return self._ask_about_picture(first, cancelled)
        read = lambda i: self._images.read_image(get_loop_img_filename(i))
        numbers = sorted({max(first, image - SHEET_STEP * i) for i in range(SHEET_IMAGES)})
        goal = self._goal_of(first)
        about = f'Scene goal: {goal}\nThis scene covers frames {first}-{last}. '
        answer = self._judge.ask(
            LOOK_INSTRUCTIONS, make_look_sheet([(i, read(i)) for i in numbers]),
            about + f'The large image is the latest frame, #{image}. Under it are frames {numbers[:-1]}, in order. '
            'Judge the latest frame, using the others for the trend.', LOOK_SCHEMA, cancelled)
        look = Look(checked_goal(answer), answer['image_health'], answer['sees'])
        # Next to better frames, an empty one is easily scored too well
        if self._is_fine(look, image, first, last) and (self._given_up == first or not self._looks_empty(image, first)):
            return look

        redo_iter = (self._incident.image if self._incident else self._find_good_start(image, first)) - 1
        possible = [c for c in CORRECTIONS.values() if c.change_scene(self._state, redo_iter) is not None]
        close_up = read(image).convert('RGB')
        close_up.thumbnail((CLOSE_UP_SIZE, CLOSE_UP_SIZE))
        answer = self._judge.ask(
            ADVICE_INSTRUCTIONS.format(corrections='\n'.join(f'- {c.name}: {c.description}' for c in possible)),
            close_up, about + f'This is frame #{image}.\n' + self._describe_settings(image) + self._describe_history(first),
            {
                'type': 'object', 'additionalProperties': False,
                'required': ['sees', 'traits', 'flaws', 'goal_match', 'image_health', 'problem', 'correction', 'why', 'new_prompt'],
                'properties': {
                    **{name: LOOK_SCHEMA['properties'][name] for name in ('sees', 'traits', 'flaws', 'goal_match', 'image_health')},
                    'problem': {'enum': PROBLEMS},
                    'correction': {'enum': [c.name for c in possible]},
                    'why': {'type': 'string', 'maxLength': 300},
                    'new_prompt': {'type': ['string', 'null'], 'maxLength': 700},
                },
            }, cancelled)
        return Look(checked_goal(answer), answer['image_health'], answer['sees'], answer['problem'],
                    answer['correction'], answer['new_prompt'], answer['why'])

    def _goal_of(self, first: int) -> str:
        sm = self._state.get_settings_manager()
        return sm.get_goal(sm.get_loopsettings_for_iter(first - 1)[0])

    def _describe_settings(self, image: int) -> str:
        find = lambda name: self._state.find_setting(name, image - 1)
        lines = {
            'Prompt': find('prompt'),
            'Negative prompt': find('neg_prompt'),
            'How much each frame changes (denoise, 0 to 1)': find('denoise_amt'),
            'How closely it follows the prompt (cfg)': find('cfg'),
            'How much of its first picture goes back into each frame (hold)': find('hold') or 0,
            'Effects': ', '.join(' '.join(str(v) for v in t.values()) for t in find('transforms') or []) or 'none',
            'Styles (LoRAs)': ', '.join(f'{l.lora_path} at {l.lora_strength}' for l in find('loras') or []),
            'Copies outlines of the frame before': 'yes' if find('canny') else None,
        }
        return 'Current settings of the scene:\n' + ''.join(f'{k}: {v}\n' for k, v in lines.items() if v not in (None, ''))

    def _describe_history(self, first: int) -> str:
        scores = [f"#{s['image']} scored {s['goal']}" for s in scores_in(self._state.events.get()) if s['image'] >= first]
        tried = self._tried.get(first)
        return ((f"Goal scores so far in this scene: {', '.join(scores)}\n" if scores else '')
                + (f"Already tried, without lasting success: {', '.join(tried)}\n" if tried else ''))

    # --- The first picture of a scene ---

    def _ask_about_picture(self, first: int, cancelled: Callable[[], bool]) -> Look:
        path = self._get_picture(first, first)
        with Image.open(path) as picture:
            picture = picture.convert('RGB')
        picture.thumbnail((CLOSE_UP_SIZE, CLOSE_UP_SIZE))
        earlier = ''.join(f'Drawn before, goal {p.look.goal}, beauty {p.look.beauty}, wrong: {p.look.weakest}. '
                          f"Prompt: {p.words.get('prompt', 'the one the scene came with')}. Avoided: {p.words.get('neg_prompt', 'the usual')}\n" for p in self._scenes[first].pictures)
        answer = self._judge.ask(
            PICTURE_INSTRUCTIONS, picture,
            f"Scene goal: {self._goal_of(first)}\nThis is the picture for the scene that starts at frame #{first}.\n"
            f"Prompt: {self._state.find_setting('prompt', first - 1)}\n{earlier}", PICTURE_SCHEMA, cancelled)
        return Look(checked_goal(answer), None, answer['sees'], why=answer['why'], beauty=answer['beauty'],
                    weakest=answer['wrong_or_missing'], settings={**answer, 'path': path})

    def _get_restarts(self) -> list[dict[str, Any]]:
        return [e for e in self._state.events.get() if e['event'] == 'restart' and e.get('by') == self._name]

    def _choose_picture(self, first: int, scene: FirstLook, look: Look) -> bool:
        """Go on with a picture that is right. Otherwise have another one drawn, or take the best of them."""
        words = {k: v for k, v in (self._pending or {}).items() if k in ('prompt', 'neg_prompt')}
        scene.pictures.append(Picture(look, look.settings['path'], words))
        enough = look.goal >= PICTURE_GOOD and look.beauty >= PICTURE_GOOD
        if enough or len(scene.pictures) >= PICTURES:
            scene.approved = True
            best = max(reversed(scene.pictures), key=lambda p: p.worth)
            if best is scene.pictures[-1]:
                return False
            return self._play(first, {**self._without_words(), **best.words}, best.path,
                              f'Took picture {scene.pictures.index(best) + 1} of {len(scene.pictures)}: {best.look.sees}')
        changes = {**(self._pending or {}), **reword(self._state, first - 1, look.settings)}
        return self._play(first, changes, None, f'Picture {len(scene.pictures) + 1} of up to {PICTURES}. {look.why}')

    def _without_words(self) -> dict[str, Any]:
        return {k: v for k, v in (self._pending or {}).items() if k not in ('prompt', 'neg_prompt')}

    def _play(self, first: int, changes: dict[str, Any], picture: Optional[str], reason: str) -> bool:
        """Make a scene again with these changes to how it was written. Without a picture, another one is drawn."""
        try:
            parsed = parse_overrides(self._state.get_settings_manager(), first - 1,
                                     {**changes, 'picture': picture} if picture else changes, for_section=True)
        except OverrideError as e:
            self._state.events.add('problem', image=first, message=f'Cannot use what {self._name} wants: {e}')
            return False
        base = self._state.get_overrides()
        base['scene_overrides'] = {i: c for i, c in base['scene_overrides'].items() if int(i) != first - 1}
        if self._state.request_restart(first, scene_overrides=parsed, instead_of=base, if_revision=self._revision, by=self._name, reason=reason):
            self._revision = self._state.get_revision()
            self._pending = changes
            self._show('correcting', reason.split('. ')[0].split(': ')[0])
        return True     # or someone else was faster, so stand by

    def _get_picture(self, first: int, last: int) -> Optional[str]:
        """Where the picture is that this attempt was drawn from, kept safe from restarts."""
        folder = Path(self._state.get_output_folder())
        noted = json.loads(self._state.get_settings(last - 1) or '{}').get('picture')
        if noted:
            return str(folder / noted) if (folder / noted).exists() else noted
        # The first scene just starts, so its first image is the picture
        (folder / 'morphs').mkdir(exist_ok=True)
        number = 1
        while (path := folder / 'morphs' / f'{first:06}-first-{number}.png').exists():
            number += 1
        self._images.copy_image_to_path(get_loop_img_filename(first), str(path))
        return str(path)

    # --- Deciding ---

    def _is_fine(self, look: Look, image: int, first: int, last: int) -> bool:
        if self._incident:
            return look.goal >= GOAL_RECOVERED and look.health > HEALTH_LOST
        return self._given_up == first or not look.is_lost(self._is_settled(image, first, last))

    def _is_settled(self, image: int, first: int, last: int) -> bool:
        """Whether the picture has had the time to show this scene, rather than the one before."""
        if image == last:
            return True
        return image - first + 1 >= min(SETTLING_IMAGES, (last - first + 1) // 2) and self._state.get_morph(image - 1) is None

    def _find_good_start(self, image: int, first: int) -> int:
        """The image after the last one in this scene that scored well, or at least passably, or the first of the scene."""
        healthy = [s for s in scores_in(self._state.events.get())
                   if first <= s['image'] < image and s['health'] is not None and s['health'] > HEALTH_LOST]
        for enough in (GOAL_GOOD, GOAL_RECOVERED):
            if good := [s['image'] for s in healthy if s['goal'] >= enough]:
                return max(good) + 1
        return first

    def _decide(self, image: int, first: int, last: int, look: Look) -> bool:
        if self._wants_first_look(image, first, last):
            scene = self._scene(first)
            busy = self._choose_picture(first, scene, look)
            if scene.approved:
                self._pending = None    # the next scene starts from what was written
            return busy
        incident = self._incident
        if incident is not None:
            self._note_result(incident, look)
        if self._is_fine(look, image, first, last):
            if incident is not None:
                self._incident = None
                self._state.events.add('recovered', image=incident.image, tries=incident.tries, by=self._name)
            elif self._looks_empty(image, first):
                # That is how this scene is meant to look, unless it gets worse
                self._accepted = first, *measure(self._images.read_image(get_loop_img_filename(image)))
            return False

        if incident is None:
            incident = self._incident = Incident(
                self._find_good_start(image, first), last, self._state.get_overrides(), [Attempt('nothing', look.goal, look.health)])
        cost = image - incident.image + 1
        if incident.tries >= self._options.tries or self._redrawn.get(first, 0) + cost > REDRAW_LIMIT * (last - first + 1):
            return self._give_up(image, first, incident)
        return self._try_again(image, first, incident, look, cost)

    def _note_result(self, incident: Incident, look: Look):
        """Fill in what is known about the last attempt now, and where the images of the one before went."""
        incident.attempts[-1].goal, incident.attempts[-1].health = look.goal, look.health
        moved = [e for e in self._state.events.get() if e['event'] == 'restart' and e.get('by') == self._name]
        incident.attempts[-2].take = moved[-1].get('take') if moved else None

    def _try_again(self, image: int, first: int, incident: Incident, look: Look, cost: int) -> bool:
        iter = incident.image - 1
        tried = self._tried.setdefault(first, [])
        name, changes = choose(look.correction, look.problem, self._state, iter, look.new_prompt, tried)
        try:
            parsed = parse_overrides(self._state.get_settings_manager(), iter, changes, for_section=True)
        except OverrideError as e:
            logger.warning("Cannot use the correction %s: %s", name, e)
            name, parsed = 'fresh_start', {}

        why = look.why if name == look.correction else ''
        number = f'Try {incident.tries + 1} of {self._options.tries}'
        reason = f"{number}: {name.replace('_', ' ')}. " + (why or look.sees)
        if not self._state.request_restart(
                incident.image, scene_overrides=parsed, instead_of=incident.overrides, if_revision=self._revision, by=self._name, reason=reason):
            return True     # someone else was faster, so stand by
        self._revision = self._state.get_revision()
        self._redrawn[first] = self._redrawn.get(first, 0) + cost
        incident.attempts.append(Attempt(name))
        tried.append(name)
        # Judge the new picture once the morph has got there, not on the way
        morph = self._state.get_morph(iter)
        images = max(RECHECK_AFTER, morph.length - morph.step + 2 if morph else 0)
        incident.recheck_at = min(incident.image + images - 1, incident.last)
        self._show('correcting', f"{number}, from image {incident.image}: {name.replace('_', ' ')}")
        return True

    def _give_up(self, image: int, first: int, incident: Incident) -> bool:
        """Go back to the best attempt and leave the scene alone from here on."""
        self._incident = None
        self._given_up = first
        best = max(reversed(incident.attempts), key=lambda a: a.worth)
        tries = f"{incident.tries} {'try' if incident.tries == 1 else 'tries'}"
        kept = 'the scene as it was' if best is incident.attempts[0] else best.name.replace('_', ' ')
        summary = (f"No luck from image {incident.image} after {tries}. Kept {kept}, which scored {best.goal} of 10."
                   if incident.tries else f"Image {incident.image} is too far back to redo within the limit for this scene.")
        self._state.events.add('gave_up', image=incident.image, reason=summary, by=self._name)
        pausing = self._options.then == 'pause' and image < self._state.get_total_iterations()
        if best.take is not None:
            try:
                if self._state.request_restore(best.take, if_revision=self._revision, by=self._name):
                    self._revision = self._state.get_revision()
                    self._pause_after_restore = summary if pausing else ''
                return True
            except (OSError, ValueError, KeyError) as e:
                logger.warning("Cannot bring back take %s: %s", best.take, e)
        return self._pause(image, summary) if pausing else False

    def _pause(self, image: int, message: str) -> bool:
        self._state.pause()
        self._state.set_warning(f"{message} Change something and reroll, or resume to leave this scene as it is.")
        self._state.events.add('pause', image=image, by=self._name)
        self._show('waiting')
        return True

    def _no_answer(self, image: int, message: str):
        """Note that there is no judge right now, once per outage, and try again a few images later."""
        if not self._no_answer_until:
            self._state.events.add('no_answer', image=image, message=message, by=self._name)
        self._no_answer_until = image + RETRY_AFTER
        self._show('unavailable', message)
