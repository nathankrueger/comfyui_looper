"""Tests for supervised runs: when the judge is asked, what is done about its answer, and who is in charge."""

import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from interactive.app_state import AppState
from interactive.loop_state import LoopStatus
from supervisor.corrections import CORRECTIONS, MORPH, choose, plan
from supervisor.judge import Cancelled, Judge, JudgeConfig, JudgeError, make_look_sheet, make_sheet
from supervisor.supervisor import Options, Supervisor, measure, scores_in
from tests.conftest import FakeEngine


def _busy_picture():
    """A picture with plenty of detail, so that only the judge finds fault with it."""
    return Image.fromarray(np.random.default_rng(1).integers(0, 255, (64, 64, 3), dtype=np.uint8))


class FakeJudge:
    """Answers from a list of goal scores, or with a function of the question."""

    def __init__(self, share=True):
        self.config = JudgeConfig(url='http://judge')
        self.share = share
        self.scores = {}            # image -> goal score; anything else scores 9
        self.advice = {'problem': 'lost_subject', 'correction': 'fresh_start', 'why': 'it is gone', 'new_prompt': None}
        self.health = 9
        self.healths = {}           # image -> health score, where it differs from that
        self.log = []
        self.questions = []
        self.failure = None
        self.gate = threading.Event()
        self.gate.set()
        self.asking = threading.Event()
        self.pictures = []          # (goal, beauty, new prompt) for each first picture; anything else is right
        self.picture_questions = []

    def acquire(self, cancelled):
        self.log.append('acquire')
        if self.failure:
            raise self.failure

    def release(self, for_good=False):
        self.log.append('unload' if for_good else 'release')

    def ask(self, instructions, image, question, schema, cancelled):
        if 'the picture for the scene' in question:
            self.picture_questions.append(question)
            goal, beauty, prompt = self.pictures.pop(0) if self.pictures else (9, 9, None)
            return {'sees': 'a picture', 'wrong_or_missing': 'the hat', 'goal_match': goal, 'beauty': beauty, 'why': 'because',
                    'prompt': prompt, 'avoid': None}
        self.questions.append(question)
        self.asking.set()
        while not self.gate.wait(0.01):
            if cancelled():
                raise Cancelled()
        number = int(question.split('latest frame, #')[-1].split('.')[0]) if 'latest frame, #' in question else int(question.split('frame #')[1].split('.')[0])
        score = self.scores.get(number, 9)
        if callable(score):
            score = score()
        answer = {'sees': f'image {number}', 'goal_match': score, 'image_health': self.healths.get(number, self.health), 'trend': 'steady'}
        return {**answer, **self.advice} if 'correction' in schema['properties'] else answer


@pytest.fixture
def supervised(make_loop, monkeypatch):
    """A run with a supervisor that checks every 5 images, unless told otherwise."""
    monkeypatch.setattr('supervisor.supervisor.SETTLING_IMAGES', 5)
    monkeypatch.setattr('supervisor.corrections.MORPH', 4)

    def make(length=20, sections=None, scores=None, start=True, unattended=False, share=True, **options):
        runner = make_loop(sections or [{'loop_iterations': length, 'prompt': 'a cat', 'denoise_amt': 0.5, 'cfg': 7}],
                           unattended=unattended)
        judge = FakeJudge(share)
        judge.scores = scores or {}
        runner.judge = judge
        runner.supervisor = Supervisor(runner.state, runner.store, judge)
        runner.picture = _busy_picture()
        draw = runner.engine.compute_iteration
        runner.engine.compute_iteration = lambda image, ls: draw(image, ls) and runner.picture
        if start:
            runner.supervisor.start(Options(**{'every': 5, 'tries': 3, 'then': 'pause', 'first_look': False, **options}), by='person')
        return runner
    return make


def _checked(runner):
    return [e['image'] for e in runner.events('check')]


def _status(runner):
    return runner.supervisor.describe()['status']


class TestWhenToLook:
    def test_checks_at_intervals_and_at_the_end_of_each_scene(self, supervised):
        runner = supervised(sections=[
            {'loop_iterations': 8, 'prompt': 'a cat', 'denoise_amt': 0.5},
            {'loop_iterations': 11, 'prompt': 'a dog'},
        ]).finish()
        # 5, end of scene 1 at 8, then 5 and 10 into scene 2. Its end comes right after a good score.
        assert _checked(runner) == [5, 8, 13, 18]
        assert 'Scene goal: a cat\nThis scene covers frames 1-8.' in runner.judge.questions[0]
        assert 'Scene goal: a dog\nThis scene covers frames 9-19.' in runner.judge.questions[2]
        assert 'frame, #13. Under it are frames [9, 11]' in runner.judge.questions[2], "the sheet must not reach into the last scene"

    def test_does_nothing_until_it_is_started(self, supervised):
        runner = supervised(start=False).finish()
        assert runner.judge.log == ['unload'] and _status(runner) == 'off'

    def test_a_blank_picture_calls_the_judge_at_once(self, supervised):
        runner = supervised(length=12, every=100)
        blank = Image.new('RGB', (64, 64), 'white')
        draw = runner.engine.compute_iteration
        def compute(image, ls):
            result = draw(image, ls)
            return blank if runner.state.get_current_iteration() == 6 else result
        runner.engine.compute_iteration = compute
        runner.finish()
        assert _checked(runner) == [7, 12]

    def test_a_picture_the_judge_does_not_mind_is_only_questioned_again_if_it_gets_worse(self, supervised):
        runner = supervised(length=30, every=100)
        shades = lambda n: Image.fromarray(np.random.default_rng(1).integers(0, n, (256, 256), dtype=np.uint8) * (255 // n))
        pictures = iter([shades(24)] * 9 + [shades(20)] * 5 + [shades(8)] * 16)    # 4.6, 4.3 and 3 bits
        draw = runner.engine.compute_iteration
        runner.engine.compute_iteration = lambda image, ls: draw(image, ls) and next(pictures)
        runner.finish()
        assert _checked(runner) == [1, 15, 30]

    def test_an_empty_picture_is_always_looked_at_twice(self, supervised):
        scores = iter([6, 2, 9])        # the sheet flatters it, the close-up does not
        runner = supervised(length=6, scores={5: lambda: next(scores)}, tries=1, then='continue')
        pictures = iter([_busy_picture()] * 4 + [Image.new('RGB', (64, 64), 'white')])
        draw = runner.engine.compute_iteration
        runner.engine.compute_iteration = lambda image, ls: draw(image, ls) and next(pictures, _busy_picture())
        runner.finish()
        assert runner.events('check')[0]['goal'] == 2 and len(runner.events('restart')) == 1

    def test_measure(self):
        detail, black = measure(_busy_picture())
        assert detail > 6 and black == 0
        assert measure(Image.new('RGB', (64, 64), 'white')) == (0, 0)
        assert measure(Image.new('RGB', (64, 64), 'black')) == (0, 1)


TWO_SCENES = [{'loop_iterations': 8, 'prompt': 'a cat', 'denoise_amt': 0.5, 'cfg': 7}, {'loop_iterations': 8, 'prompt': 'a dog'}]


class TestFirstLook:
    def _run(self, supervised, pictures=(), sections=TWO_SCENES, **options):
        runner = supervised(sections=sections, start=False)
        runner.judge.pictures = list(pictures)
        runner.supervisor.start(Options(**{'every': 100, 'tries': 3, 'then': 'pause', **options}), by='person')
        runner.finish()
        assert runner.error is None and not runner.events('problem')
        return runner

    def test_is_on_unless_turned_off(self):
        assert Options().first_look

    def test_judges_the_picture_of_every_scene_and_goes_on_if_it_is_right(self, supervised):
        runner = self._run(supervised)
        assert [q.split('starts at frame #')[1].split('.')[0] for q in runner.judge.picture_questions] == ['1', '9']
        assert not runner.events('restart') and [e.get('beauty') for e in runner.events('check')][:1] == [9]

    def test_a_wrong_picture_is_drawn_again_from_a_better_prompt(self, supervised):
        runner = self._run(supervised, pictures=[(4, 9, 'a black cat'), (9, 9, None)])
        assert [e['image'] for e in runner.events('restart')] == [1]
        assert 'Prompt: a black cat' in runner.judge.picture_questions[1]
        prompts = [c.prompt for c in runner.engine.calls]
        assert prompts[-9] == 'a black cat' and prompts[-1] == 'a dog', "the next scene keeps its own prompt"
        assert runner.state.get_latest_image_index() == 16

    def test_takes_the_best_picture_if_none_is_right(self, supervised):
        runner = self._run(supervised, pictures=[(4, 9, 'one'), (7, 7, 'two'), (5, 5, 'three'), (3, 9, None)])
        assert len(runner.events('restart')) == 4, "three more pictures, then back to the best one"
        assert [c.prompt for c in runner.engine.calls][-9] == 'one', "that is what the second picture was drawn from"
        assert len(runner.judge.picture_questions) == 5, "four for the first scene and one for the second"

    def test_can_be_turned_off(self, supervised):
        runner = self._run(supervised, pictures=[(1, 1, 'nope')], first_look=False)
        assert not runner.judge.picture_questions and not runner.events('restart')

    def test_leaves_flashes_alone(self, supervised):
        runner = self._run(supervised, sections=[{**TWO_SCENES[0], 'loop_iterations': 3}, TWO_SCENES[1]])
        assert [q.split('starts at frame #')[1].split('.')[0] for q in runner.judge.picture_questions] == ['4']



class TestCorrecting:
    def test_goes_back_to_the_last_good_image_and_tries_again(self, supervised):
        scores = iter([3, 3, 8])        # the sheet, the close-up, and then the new image 11
        runner = supervised(scores={10: lambda: next(scores)}).finish()

        restart, = runner.events('restart')
        assert restart['image'] == 6 and restart['by'] == 'muse', "5 was the last good one"
        assert restart['set_scene'] == {'morph': 4} and restart['reason'] == 'Try 1 of 3: fresh start. it is gone'
        assert runner.takes()['001']['images'] == 5
        assert runner.events('recovered')[0]['tries'] == 1
        # looked at again 6 images after going back, then as usual
        assert _checked(runner) == [5, 10, 11, 16, 20]
        assert [s['image'] for s in runner.supervisor.describe()['scores']] == [5, 11, 16, 20]
        assert runner.state.get_latest_image_index() == 20

    @pytest.mark.parametrize('scores, image', [
        ({5: 9, 10: 5, 15: 2}, 6), ({5: 9, 10: 6, 15: 2}, 6), ({5: 6, 10: 6, 15: 2}, 11), ({5: 5, 10: 5, 15: 2}, 1)])
    def test_goes_back_to_a_good_image_or_at_least_a_passable_one(self, supervised, scores, image):
        runner = supervised(length=30, scores=scores).finish()
        assert [r['image'] for r in runner.events('restart')] == [image]

    def test_a_picture_that_falls_apart_is_enough(self, supervised):
        runner = supervised(length=10, scores={5: 8}, tries=1, then='continue')
        runner.judge.health = 5
        runner.finish()
        assert runner.events('restart')

    def test_a_single_low_score_is_not_enough(self, supervised):
        scores = iter([3, 7])
        runner = supervised(scores={10: lambda: next(scores)}).finish()
        assert not runner.events('restart')
        assert [e['goal'] for e in runner.events('check')] == [9, 7, 9, 9]

    def test_a_new_scene_gets_time_to_settle(self, supervised, monkeypatch):
        monkeypatch.setattr('supervisor.supervisor.SETTLING_IMAGES', 10)
        runner = supervised(scores={5: 2}).finish()
        assert not runner.events('restart') and runner.events('check')[0]['goal'] == 2

    def test_a_morph_is_not_judged_before_it_is_through(self, supervised):
        sections = [{'loop_iterations': 5, 'prompt': 'a cat', 'denoise_amt': 0.5}, {'loop_iterations': 20, 'prompt': 'a dog', 'morph': 12}]
        runner = supervised(sections=sections, scores={i: 2 for i in range(6, 18)}).finish()
        assert not runner.events('restart'), "no dog yet, but on the way"

    def test_a_correction_is_judged_once_its_morph_is_through(self, supervised, monkeypatch):
        monkeypatch.setattr('supervisor.corrections.MORPH', 8)
        runner = supervised(length=30, scores={10: 2}).finish()
        restart, = runner.events('restart')
        checked = _checked(runner)
        assert restart['image'] == 6 and checked[checked.index(10) + 1] == 14

    def test_waits_for_the_morph_that_the_scene_has_anyway(self, supervised):
        sections = [{'loop_iterations': 5, 'prompt': 'a cat', 'denoise_amt': 0.5}, {'loop_iterations': 30, 'prompt': 'a dog', 'morph': 9, 'cfg': 7}]
        after = iter([2, 2])
        runner = supervised(sections=sections, scores={10: 3, 15: lambda: next(after, 9)})
        runner.judge.advice = {**runner.judge.advice, 'correction': 'stronger_prompt'}
        runner.finish()
        assert runner.events('restart')[0]['image'] == 6 and _checked(runner)[_checked(runner).index(15) + 1] == 15, \
            "6 to 14 are the morph"

    def test_looks_again_soon_if_it_may_be_slipping(self, supervised):
        assert _checked(supervised(length=40, scores={10: 5}, every=10).finish()) == [10, 16, 26, 36, 40]

    def test_trouble_that_comes_back_gets_another_correction(self, supervised):
        after = iter([2, 2])
        runner = supervised(length=30, scores={10: 2, 16: lambda: next(after, 9)}).finish()
        first, second = runner.events('restart')
        assert 'fresh start' in first['reason'] and 'fresh start' not in second['reason']
        question = [q for q in runner.judge.questions if 'Already tried' in q][-1]
        assert 'lasting success: fresh_start' in question and '#11 scored 9' in question

    def test_every_try_starts_from_the_settings_before_the_trouble(self, supervised):
        runner = supervised(scores={10: 2, 11: 3}, then='continue')
        wanted = iter(['stronger_prompt', 'more_change', 'stronger_prompt'])
        ask = runner.judge.ask
        def ask_with_choice(instructions, image, question, schema, cancelled):
            if 'correction' in schema['properties']:
                runner.judge.advice = {**runner.judge.advice, 'correction': next(wanted, 'fresh_start')}
            return ask(instructions, image, question, schema, cancelled)
        runner.judge.ask = ask_with_choice
        runner.finish()

        restarts = runner.events('restart')
        assert [r['image'] for r in restarts] == [6, 6, 6]
        assert restarts[0]['set_scene'] == {'cfg': 8} and restarts[1]['set_scene'] == {'denoise_amt': 0.6}
        assert 'stronger prompt' not in restarts[2]['reason'], "the third try repeats the first"
        assert [take['scene_overrides'] for take in runner.takes().values()] == [{}, {'5': {'cfg': 8}}, {'5': {'denoise_amt': 0.6}}]
        assert any('Already tried, without lasting success: stronger_prompt, more_change' in q for q in runner.judge.questions)

    def test_keeps_the_best_attempt_and_goes_on(self, supervised):
        after = iter([2, 2, 5, 5, 3, 3])    # sheet and close-up of image 11, for each of three tries
        runner = supervised(scores={10: 1, 11: lambda: next(after, 9)}, then='continue').finish()

        assert len(runner.events('restart')) == 3
        restore, = runner.events('restore')
        assert restore['restored'] == 3, "the second try is what the third one replaced"
        assert [s['goal'] for s in runner.supervisor.describe()['scores'][:2]] == [9, 5]
        assert 'which scored 5 of 10' in runner.events('gave_up')[0]['reason']
        assert runner.state.get_latest_image_index() == 20
        assert sorted(runner.takes()) == ['001', '002', '004'], "nothing is lost"
        assert len(runner.store.list_images()) == 20
        assert runner.state.get_overrides() == {'scene_overrides': {'5': {'cfg': 8}}, 'frame_overrides': {}}, \
            "the changes that belong to those images came back with them"

    def test_gives_up_and_waits_for_the_user(self, supervised):
        runner = supervised(scores={10: 2, **{i: 3 for i in range(11, 21)}}, tries=1).start()
        runner.wait_for_status(LoopStatus.PAUSED)
        assert _status(runner) == 'waiting'
        assert 'after 1 try' in runner.state.get_warning() and 'Change something and reroll' in runner.state.get_warning()
        latest = runner.state.get_latest_image_index()

        runner.state.resume()
        runner.wait_for_status(LoopStatus.COMPLETED)
        assert len(runner.events('restart')) == 1, "the scene is left alone after that"
        assert latest == 11 and runner.state.get_latest_image_index() == 20

    def test_waits_for_the_user_with_the_best_attempt_in_place(self, supervised):
        after = iter([5, 5, 2, 2])
        runner = supervised(scores={10: 1, 11: lambda: next(after, 9)}, tries=2).start()
        runner.wait_for_status(LoopStatus.PAUSED)
        assert runner.events('restore')[0]['restored'] == 2 and _status(runner) == 'waiting'
        assert runner.state.get_latest_image_index() == 11
        assert [e['event'] for e in runner.state.events.get()][-3:] == ['gave_up', 'restore', 'pause']

    def test_a_collapsed_picture_is_never_the_best_attempt(self, supervised):
        runner = supervised(scores={10: 6, 11: 5}, tries=1, then='continue')
        runner.judge.healths = {10: 2}
        runner.finish()
        assert len(runner.events('restart')) == 1 and len(runner.events('gave_up')) == 1
        assert not runner.events('restore'), "a healthy image is worth more than a point for the goal"

    def test_a_correction_nobody_could_judge_does_not_follow_into_the_next_scene(self, supervised):
        runner = supervised(sections=[
            {'loop_iterations': 10, 'prompt': 'a cat', 'denoise_amt': 0.5, 'cfg': 7},
            {'loop_iterations': 10, 'prompt': 'a dog'},
        ], scores={10: 2})
        def acquire(cancelled):
            if runner.events('restart') and runner.state.get_latest_image_index() <= 10:
                raise JudgeError('gone')
        runner.judge.acquire = acquire
        runner.finish()
        assert len(runner.events('restart')) == 1 and runner.events('no_answer')
        assert not runner.events('recovered')

    def test_never_redraws_more_than_twice_the_length_of_the_scene(self, supervised):
        runner = supervised(length=12, scores={5: 2, 6: 2, 10: 2}, tries=10, then='continue').finish()
        redrawn = sum(e['images'] for e in runner.events('restart'))
        assert 12 < redrawn <= 24
        assert runner.events('gave_up')

    def test_trouble_in_one_scene_does_not_touch_the_next(self, supervised):
        scores = iter([2, 2])
        runner = supervised(sections=[
            {'loop_iterations': 10, 'prompt': 'a cat', 'denoise_amt': 0.5, 'cfg': 7},
            {'loop_iterations': 10, 'prompt': 'a dog'},
        ], scores={10: lambda: next(scores, 9)})
        runner.judge.advice = {**runner.judge.advice, 'correction': 'stronger_prompt'}
        runner.finish()
        cfg = [json.loads(runner.state.get_settings(i))['cfg'] for i in range(20)]
        assert cfg == [7] * 5 + [8] * 5 + [7] * 10


class TestWhoIsInCharge:
    @pytest.mark.parametrize('step_in', [
        lambda state: state.apply_scene_override(12, {'cfg': 3.0}),
        lambda state: state.request_restart(6),
    ])
    def test_stands_by_once_a_person_changes_something(self, supervised, step_in):
        runner = supervised(scores={i: 1 for i in range(5, 21)})
        runner.judge.gate.clear()
        runner.start()
        runner.wait(runner.judge.asking.is_set)     # thinking about image 5
        step_in(runner.state)
        runner.judge.gate.set()
        runner.wait_for_status(LoopStatus.COMPLETED)
        assert _status(runner) == 'standing_by'
        assert not [e for e in runner.events('restart') if e.get('by') == 'muse']

    def test_a_person_can_hand_the_run_back(self, supervised):
        runner = supervised()
        runner.state.apply_scene_override(2, {'cfg': 3.0})
        assert _status(runner) == 'standing_by'
        runner.supervisor.start(by='person')
        assert _status(runner) == 'watching'
        runner.finish()
        assert _checked(runner) == [5, 10, 15, 20]

    def test_a_pause_does_not_wait_for_the_judge_and_the_check_is_made_up_for(self, supervised):
        runner = supervised()
        runner.judge.gate.clear()
        runner.start()
        runner.wait(runner.judge.asking.is_set)
        runner.state.pause()
        started = time.monotonic()
        runner.wait(lambda: runner.supervisor._visit and not runner.supervisor._visit.is_alive())
        assert time.monotonic() - started < 1 and runner.judge.log[-1] == 'release'
        assert _checked(runner) == []
        runner.judge.gate.set()
        runner.state.resume()
        runner.wait_for_status(LoopStatus.COMPLETED)
        assert _checked(runner) == [5, 10, 15, 20], "pausing alone is no reason to stand by"

    def test_turning_it_off_ends_a_check(self, supervised):
        runner = supervised()
        runner.judge.gate.clear()
        runner.start()
        runner.wait(runner.judge.asking.is_set)
        runner.supervisor.stop(by='person')
        runner.wait_for_status(LoopStatus.COMPLETED)
        assert _checked(runner) == [] and 'unload' in runner.judge.log

    def test_a_stale_command_changes_nothing(self, make_loop):
        runner = make_loop().finish()
        before = runner.state.get_revision()
        runner.state.apply_frame_override(3, {'cfg': 3.0})
        assert not runner.state.request_restart(2, {'cfg': 9.0}, if_revision=before)
        assert runner.state.get_overridden_frames() == {3: ['cfg']} and not runner.state.has_pending_command()


class TestNoAnswer:
    def test_the_run_goes_on_without_a_judge(self, supervised):
        runner = supervised()
        runner.judge.failure = JudgeError('the server is busy with qwen4')
        runner.start()
        runner.wait(lambda: runner.events('no_answer'))
        runner.wait_for_status(LoopStatus.COMPLETED)
        assert len(runner.events('no_answer')) == 1, "said once, not at every attempt"
        assert runner.events('no_answer')[0]['message'] == 'the server is busy with qwen4'
        assert runner.judge.log.count('acquire') == 4 and _status(runner) == 'unavailable'

    def test_even_a_bug_does_not_end_the_run(self, supervised):
        runner = supervised()
        runner.judge.ask = lambda *args: {}['oops']
        runner.finish()
        assert 'internal error' in runner.events('no_answer')[0]['message']

    def test_the_card_is_given_back_after_every_visit_and_at_the_end(self, supervised):
        runner = supervised(length=10, share=False).finish()
        assert runner.judge.log[:4] == ['acquire', 'release', 'acquire', 'release']
        runner.wait(lambda: runner.judge.log[-1] == 'unload')

    def test_the_card_is_given_back_when_the_run_is_stopped(self, supervised):
        runner = supervised(length=1000).start()
        runner.wait(lambda: runner.events('check'))
        runner.state.request_stop()
        runner.thread.join(5)
        assert not runner.thread.is_alive() and runner.judge.log[-1] == 'unload'


class TestUnattended:
    def test_corrects_and_finishes(self, supervised):
        runner = supervised(scores={10: 2, 11: 3}, unattended=True, then='continue').start()
        runner.thread.join(10)
        assert not runner.thread.is_alive() and runner.error is None
        assert len(runner.events('restart')) == 3 and len(runner.store.list_images()) == 20
        assert runner.judge.log[-1] == 'unload'


class TestAcrossSessions:
    def test_scores_follow_the_images_in_and_out_of_takes(self):
        check = lambda image, goal: {'event': 'check', 'image': image, 'goal': goal}
        events = [check(5, 9), check(10, 2), {'event': 'restart', 'image': 6, 'take': 1}, check(11, 1)]
        assert [(s['image'], s['goal']) for s in scores_in(events)] == [(5, 9), (11, 1)]
        events.append({'event': 'restore', 'image': 6, 'restored': 1, 'take': 2})
        assert [(s['image'], s['goal']) for s in scores_in(events)] == [(5, 9), (10, 2)]
        events.append({'event': 'restore', 'image': 6, 'restored': 2, 'take': 3})
        assert [(s['image'], s['goal']) for s in scores_in(events)] == [(5, 9), (11, 1)]

    @pytest.mark.parametrize('stopped', [False, True])
    def test_a_reopened_run_is_supervised_as_before(self, supervised, stopped):
        runner = supervised(every=7, tries=2, then='continue')
        if stopped:
            runner.supervisor.stop(by='person')
        again = Supervisor(runner.state, runner.store, FakeJudge())
        again.continue_from_log()
        now = again.describe()
        assert now['on'] != stopped
        assert stopped or (now['every'], now['tries'], now['then'], now['first_look']) == (7, 2, 'continue', False)

    @pytest.mark.parametrize('bad', [{'every': 2}, {'every': '9'}, {'tries': 0}, {'tries': True}, {'then': 'panic'}, {'speed': 1}, {'first_look': 'yes'}])
    def test_bad_options_are_refused(self, supervised, bad):
        with pytest.raises(ValueError):
            supervised().supervisor.with_defaults(bad)


class TestSessions:
    """Through the same door as the web pages: AppState, with only the two models replaced."""

    @pytest.fixture
    def app(self, tmp_path, monkeypatch):
        monkeypatch.setattr('interactive.app_state.PROJECT_ROOT', tmp_path)
        monkeypatch.setattr('interactive.app_state.LOOP_IMG', str(tmp_path / 'looper.png'))
        monkeypatch.setattr('workflow.looper_workflow.LOOP_IMG', str(tmp_path / 'looper.png'))
        monkeypatch.setattr('workflow.looper_workflow.open_run.__defaults__', (str(tmp_path / 'looper.png'), None))
        monkeypatch.setattr('interactive.app_state.create_workflow', lambda *_: FakeEngine())
        monkeypatch.setattr('interactive.app_state.Judge', lambda config, client, share: FakeJudge(share))
        self.workflow = tmp_path / 'w.json'
        self.workflow.write_text(json.dumps({'version': 1, 'all_settings': [{'loop_iterations': 12, 'prompt': 'a cat', 'denoise_amt': 0.5}]}))
        app = AppState('sdxl', 'http://comfyui', None, 'gif', None, {}, judge_config=JudgeConfig(url='http://judge'))
        yield app
        app.stop_loop()

    def finish(self, app):
        deadline = time.monotonic() + 5
        while app.get_loop_state().get_status() != LoopStatus.COMPLETED:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        return app.get_supervisor().describe()

    def test_start_stop_and_reopen(self, app, tmp_path):
        folder = tmp_path / 'output' / 'run'
        app.start_loop(str(self.workflow), str(folder), supervise={'every': 4})
        shown = self.finish(app)
        assert shown['every'] == 4 and shown['tries'] == 3 and shown['scores']
        app.stop_loop()
        assert app.get_supervisor() is None

        app.resume_loop('run')
        again = app.get_supervisor().describe()
        assert (again['on'], again['every'], again['scores']) == (True, 4, shown['scores'])

    def test_unsupervised_unless_asked(self, app, tmp_path):
        app.start_loop(str(self.workflow), str(tmp_path / 'output' / 'run'))
        shown = self.finish(app)
        assert not shown['on'] and not shown['scores']

    def test_bad_options_leave_nothing_behind(self, app, tmp_path):
        with pytest.raises(ValueError, match='every'):
            app.start_loop(str(self.workflow), str(tmp_path / 'output' / 'run'), supervise={'every': 1})
        assert not (tmp_path / 'output').exists() and not app.is_loop_running()

    def test_nobody_to_ask(self, app, tmp_path):
        app._judge_config = None
        with pytest.raises(ValueError, match='supervisor.example.json'):
            app.start_loop(str(self.workflow), str(tmp_path / 'output' / 'run'), supervise={})
        app.start_loop(str(self.workflow), str(tmp_path / 'output' / 'run'))
        assert app.get_supervisor() is None


class TestCorrections:
    @pytest.fixture
    def state(self, make_loop):
        return make_loop([
            {'loop_iterations': 10, 'prompt': 'a cat', 'cfg': 7, 'denoise_amt': '0.8 if n == offset else 0.6',
             'canny': {'low_thresh': 0.1, 'high_thresh': 0.5, 'strength': 0.6},
             'loras': [{'lora_path': 'a.safetensors', 'lora_strength': 1.2}, {'lora_path': 'b.safetensors', 'lora_strength': '0.1*n'}],
             'transforms': [{'name': 'zoom_in', 'zoom_amt': 0.02}, {'name': 'fisheye', 'strength': '0.1 + 0.01*n'},
                            {'name': 'wave', 'period': 10, 'strength': 0.4, 'rate': 2}]},
            {'loop_iterations': 10, 'prompt': 'a dog'},
        ]).state

    @pytest.mark.parametrize('name, scene', [
        ('more_change', {'denoise_amt': 'max(0, min(0.95, (0.8 if n == offset else 0.6) + 0.1))'}),
        ('stronger_prompt', {'cfg': 8}),
        ('weaker_prompt', {'cfg': 6}),
        ('drop_outline', {'canny': None, 'morph': MORPH}),
        ('lighter_styles', {'loras': [{'lora_path': 'a.safetensors', 'lora_strength': 0.9},
                                      {'lora_path': 'b.safetensors', 'lora_strength': '(0.1*n) * 0.75'}]}),
        ('softer_edges', {'transforms': [{'name': 'zoom_in', 'zoom_amt': 0.02}, {'name': 'fisheye', 'strength': '(0.1 + 0.01*n) * 0.5'},
                                         {'name': 'wave', 'period': 10, 'strength': 0.2, 'rate': 2}]}),
        ('no_edge_effects', {'transforms': [{'name': 'zoom_in', 'zoom_amt': 0.02}]}),
        ('calmer_effects', {'transforms': [{'name': 'zoom_in', 'zoom_amt': 0.01}, {'name': 'fisheye', 'strength': '(0.1 + 0.01*n) * 0.5'},
                                           {'name': 'wave', 'period': 10, 'strength': 0.2, 'rate': 2}]}),
    ])
    @pytest.mark.parametrize('iter', [3, 14])       # in the scene that sets everything, and in one that inherits it
    def test_what_each_one_changes(self, state, name, scene, iter):
        assert plan(name, state, iter) == scene

    def test_every_correction_passes_the_same_checks_as_a_change_by_hand(self, state):
        from utils.json_spec import parse_overrides
        sm = state.get_settings_manager()
        for name in CORRECTIONS:
            for iter in (0, 3, 14):
                changes = plan(name, state, iter, 'a big cat')
                parse_overrides(sm, iter, changes, for_section=True)

    def test_calmer_effects_leave_out_what_cannot_be_halved(self, state):
        state.apply_scene_override(3, {'transforms': [{'name': 'kaleidoscope', 'segments': 6}, {'name': 'hue_shift', 'shift_deg': 5}]})
        assert plan('calmer_effects', state, 3) == {'transforms': [{'name': 'hue_shift', 'shift_deg': 5}]}
        state.apply_scene_override(3, {'transforms': [{'name': 'hue_shift', 'shift_deg': 5}]})
        assert plan('calmer_effects', state, 3) is None, "colors move nothing"

    def test_a_new_picture_is_morphed_into(self, state):
        assert plan('fresh_start', state, 3) == {'morph': MORPH}
        assert plan('rewrite_prompt', state, 3, 'a big cat') == {'prompt': 'a big cat', 'morph': MORPH}
        assert plan('fresh_start', state, 0) == {}, "there is no picture to change yet"
        state.apply_scene_override(3, {'morph': 5})
        assert plan('fresh_start', state, 4) == {'morph': 5}, "as long as this run's own morphs"

    @pytest.mark.parametrize('prompt', [None, '', '  ', 'x' * 801, 7])
    def test_a_useless_prompt_is_not_used(self, state, prompt):
        name, changes = choose('rewrite_prompt', 'lost_subject', state, 3, prompt, [])
        assert name == 'calmer_effects' and 'prompt' not in changes

    def test_the_judge_cannot_choose_anything_else(self, state):
        assert choose('delete_everything', 'none', state, 3, None, [])[0] in CORRECTIONS

    def test_does_not_repeat_itself_until_nothing_is_left(self, state):
        tried = []
        for _ in CORRECTIONS:
            tried.append(choose('fresh_start', 'harsh', state, 3, 'a big cat', tried)[0])
        assert sorted(tried) == sorted(CORRECTIONS)
        assert choose('fresh_start', 'harsh', state, 3, None, tried)[0] == 'fresh_start'


class FakeServer:
    """The parts of a llama.cpp server and of ComfyUI that the judge uses."""

    def __init__(self, monkeypatch, **models):
        self.models = {'muse-lite': 'unloaded', **models}
        self.free = [6.0, 6.0, 22.0]    # GB, one after the other
        self.answer = '{"sees": "x"}'
        self.log = []
        monkeypatch.setattr('supervisor.judge.requests', SimpleNamespace(get=self.get, post=self.post))
        monkeypatch.setattr('supervisor.judge.POLL_SECS', 0)
        self.comfyui = SimpleNamespace(unload_models=lambda: self.log.append('comfyui unloads'), get_free_vram=self.get_free)

    def get_free(self):
        gb = self.free.pop(0) if len(self.free) > 1 else self.free[0]
        self.log.append(f'{gb:.0f} GB free')
        return gb * 2**30

    def get(self, url, headers, timeout):
        assert headers == {'Host': 'nice-name'}
        data = {'data': [{'id': name, 'status': {'value': state}} for name, state in self.models.items()]}
        return SimpleNamespace(json=lambda: data, raise_for_status=lambda: None)

    def post(self, url, headers, json, timeout, stream=False):
        action = url.rsplit('/', 1)[-1]
        if action == 'completions':
            return FakeStream(self.answer)
        self.log.append(action)
        self.models[json['model']] = {'load': 'loaded', 'unload': 'unloaded'}[action]
        return SimpleNamespace(raise_for_status=lambda: None)

    def judge(self, share):
        return Judge(JudgeConfig(url='http://judge/', host='nice-name'), self.comfyui, share)


class FakeStream:
    ok, status_code = True, 200

    def __init__(self, text):
        self.text = text

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def iter_lines(self):
        for char in self.text:
            yield b'data: ' + json.dumps({'choices': [{'delta': {'content': char}}]}).encode()
            yield b''
        yield b'data: [DONE]'


never = lambda: False


class TestSharingTheCard:
    def test_loads_only_once_the_memory_is_really_free(self, monkeypatch):
        server = FakeServer(monkeypatch)
        judge = server.judge(share=False)
        judge.acquire(never)
        assert server.log == ['comfyui unloads', '6 GB free', '6 GB free', '22 GB free', 'load']
        judge.release()
        assert server.log[-1] == 'unload'

    def test_stays_loaded_when_sharing(self, monkeypatch):
        server = FakeServer(monkeypatch)
        judge = server.judge(share=True)
        judge.acquire(never), judge.release(), judge.acquire(never), judge.release()
        assert server.log.count('load') == 1 and 'unload' not in server.log
        judge.release(for_good=True)
        assert server.log[-1] == 'unload'

    def test_leaves_a_model_alone_that_someone_else_loaded(self, monkeypatch):
        server = FakeServer(monkeypatch, **{'muse-lite': 'loaded'})
        judge = server.judge(share=True)
        judge.acquire(never), judge.release(for_good=True)
        assert server.log == []

        server.models = {'muse-lite': 'unloaded', 'qwen4': 'loaded'}
        with pytest.raises(JudgeError, match='busy with qwen4'):
            judge.acquire(never)
        assert server.log == []

    def test_wakes_a_sleeping_model_by_loading_it_again(self, monkeypatch):
        server = FakeServer(monkeypatch, **{'muse-lite': 'sleeping', 'qwen4': 'sleeping'})
        server.judge(share=True).acquire(never)
        assert server.log[-2:] == ['unload', 'load']

    def test_does_not_load_into_a_full_card(self, monkeypatch):
        monkeypatch.setattr('supervisor.judge.FREE_TIMEOUT_SECS', 0)
        server = FakeServer(monkeypatch)
        server.free = [9.0]
        with pytest.raises(JudgeError, match='17.5 GB of video memory and only 9.0 are free'):
            server.judge(share=True).acquire(never)
        assert 'load' not in server.log

    @pytest.mark.parametrize('answer, problem', [('{"sees": "x"', 'cut off'), ('{}', 'no sees'), ('', 'cut off'), ('7', 'cut off')])
    def test_bad_answers(self, monkeypatch, answer, problem):
        server = FakeServer(monkeypatch)
        server.answer = answer
        with pytest.raises(JudgeError, match=problem):
            server.judge(share=True).ask('', Image.new('RGB', (8, 8)), '', {'required': ['sees']}, never)

    def test_hangs_up_when_nobody_is_waiting(self, monkeypatch):
        server = FakeServer(monkeypatch)
        with pytest.raises(Cancelled):
            server.judge(share=True).ask('', Image.new('RGB', (8, 8)), '', {'required': []}, lambda: True)

    def test_config(self, tmp_path):
        path = tmp_path / 'supervisor.json'
        assert JudgeConfig.load(str(path)) is None
        path.write_text('{"url": "http://x", "share": false}')
        assert JudgeConfig.load(str(path)).model == 'muse-lite'
        path.write_text('{"model": "muse"}')
        with pytest.raises(ValueError, match='needs a "url"'):
            JudgeConfig.load(str(path))

    def test_look_sheet_shows_the_latest_frame_large(self):
        colors = ['red', 'lime', 'blue', 'white']
        sheet = make_look_sheet([(i, Image.new('RGB', (128, 64), c)) for i, c in enumerate(colors)])
        assert sheet.size == (768, 384 + 128)
        assert [sheet.getpixel((x, y)) for x, y in [(400, 200), (100, 450), (400, 450), (700, 450)]] == [
            (255, 255, 255), (255, 0, 0), (0, 255, 0), (0, 0, 255)]

    def test_sheet_is_in_reading_order(self):
        colors = ['red', 'lime', 'blue', 'white']
        sheet = make_sheet([(i, Image.new('RGB', (128, 64), c)) for i, c in enumerate(colors)])
        assert sheet.size == (384 * 3, 192 * 2)
        assert [sheet.getpixel((x, y)) for x, y in [(300, 100), (700, 100), (1100, 100), (300, 300)]] == [
            (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255)]
