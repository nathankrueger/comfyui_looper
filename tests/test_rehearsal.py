"""Tests for rehearsals: every scene played in short, tuned by the judge, and saved as a new workflow."""

import json

import numpy as np
import pytest
from PIL import Image

from interactive.loop_state import LoopStatus
from supervisor.corrections import KNOBS, tune
from supervisor.rehearsal import IMAGES_AFTER_MORPH, SCHEMA, Rehearsal, apply_results, shorten
from supervisor.supervisor import GUIDE, Options
from tests.test_supervisor import FakeJudge
from utils.json_spec import SettingsManager

NOTHING = {**{name: None for name in KNOBS}, 'drop_effects': [], 'new_picture': False, 'prompt': None, 'avoid': None}
ZOOM = {'name': 'zoom_in', 'zoom_amt': 0.03}
SHOW = [
    {'loop_iterations': 50, 'prompt': 'a cat', 'denoise_amt': 0.5, 'cfg': 7, 'transforms': [ZOOM]},
    {'loop_iterations': 50, 'prompt': 'a dog', 'cfg': 6},
]


class FakeCritic(FakeJudge):
    """
    Gives each attempt the next answer from a list: scores for goal, health and beauty, and what to
    change. Likewise for each picture: goal, beauty and a new prompt. Everything else is great.
    """

    def __init__(self, *answers, pictures=()):
        super().__init__()
        self.answers, self.pictures = list(answers), list(pictures)
        self.picture_questions = []

    def ask(self, instructions, image, question, schema, cancelled):
        if 'the picture for the scene' in question:
            self.picture_questions.append(question)
            goal, beauty, prompt, *avoid = self.pictures.pop(0) if self.pictures else (9, 9, None)
            return {'sees': 'a picture', 'wrong_or_missing': 'the hat', 'goal_match': goal, 'beauty': beauty, 'why': 'because', 'prompt': prompt,
                    'avoid': avoid[0] if avoid else None}
        self.questions.append(question)
        (goal, health, beauty), wanted = self.answers.pop(0) if self.answers else ((9, 9, 9), {})
        return {'sees': 'something', 'goal_match': goal, 'image_health': health, 'beauty': beauty, 'weakest': 'the hat', 'why': 'because',
                **NOTHING, **wanted}


@pytest.fixture
def rehearse(make_loop, tmp_path, monkeypatch):
    monkeypatch.setattr('supervisor.rehearsal.USER_WORKFLOWS', tmp_path / 'user')

    def make(*answers, sections=None, tries=3, pictures=()):
        show = tmp_path / 'show.json'
        show.write_text('{\n// a comment\n"version": 1, "morph": 4, "all_settings": ' + json.dumps(sections or SHOW) + '}')
        short = json.loads(open(shorten(str(show), str(tmp_path / 'short'))).read())
        runner = make_loop(short['all_settings'], unattended=False)
        runner.state.get_settings_manager().workflow.morph = short['morph']
        runner.judge = FakeCritic(*answers, pictures=pictures)
        runner.supervisor = Rehearsal(runner.state, runner.store, runner.judge, str(show))
        # Every drawn picture is another one, so that they can be told apart
        draw = runner.engine.compute_iteration
        runner.engine.compute_iteration = lambda image, s: draw(image, s) and Image.fromarray(
            np.random.default_rng(len(runner.engine.calls)).integers(0, 255, (64, 64, 3), dtype=np.uint8))
        runner.supervisor.start(Options(tries=tries, then='continue'), by='person')
        runner.finish()
        assert runner.error is None and not runner.events('problem')
        runner.tuned = json.loads(open(runner.supervisor.result).read())
        return runner
    return make


def test_every_scene_is_cut_to_the_way_in_and_a_few_images(tmp_path):
    show = tmp_path / 'show.json'
    scenes = [*SHOW, {'loop_iterations': 5, 'prompt': 'a cow'}, {'loop_iterations': 90, 'prompt': 'a fox', 'morph': 0, 'canny': None}]
    show.write_text(json.dumps({'version': 1, 'morph': 4, 'all_settings': scenes, 'scene_overrides': {'3': {'cfg': 2}}}))
    short = json.loads(open(shorten(str(show), str(tmp_path / 'r'))).read())
    assert [s['loop_iterations'] for s in short['all_settings']] == [4 + IMAGES_AFTER_MORPH, 4 + IMAGES_AFTER_MORPH, 5, IMAGES_AFTER_MORPH]
    assert 'scene_overrides' not in short and short['all_settings'][3]['canny'] is None and short['morph'] == 4


class TestRehearsal:
    def test_looks_at_the_picture_and_at_the_end_of_each_scene(self, rehearse):
        runner = rehearse()
        assert [(e['image'], e.get('health')) for e in runner.events('check')] == [(1, None), (16, 9), (17, None), (32, 9)]
        assert not runner.events('restart') and len(runner.events('settled')) == 2
        assert 'Frames 17 to 20 are the way' in runner.judge.questions[1] and 'the way from' not in runner.judge.questions[0]

    def test_tries_what_the_judge_wants_until_it_is_good(self, rehearse):
        runner = rehearse(((9, 9, 5), {'hold': 0.2, 'zoom': 0.01}), ((9, 9, 6), {'spiral': 0.1}))
        assert [e['image'] for e in runner.events('restart')] == [1, 1]
        first, second = runner.tuned['all_settings']
        assert first['hold'] == 0.2 and first['transforms'] == [{'name': 'zoom_in', 'zoom_amt': 0.01}, {'name': 'spiral', 'strength': 0.1}]
        assert 'Attempt 1: goal 9, health 9, beauty 5' in runner.judge.questions[1]

    def test_what_one_scene_got_does_not_reach_the_next(self, rehearse):
        runner = rehearse(((9, 9, 5), {'hold': 0.2, 'zoom': 0.01, 'cfg': 5}))
        first, second = runner.tuned['all_settings']
        assert (first['cfg'], second['cfg']) == (5, 6) and second['transforms'] == [ZOOM] and second['hold'] is None
        sm = SettingsManager(runner.supervisor.result, {})
        sm.validate()
        assert sm.get_setting_for_iter('hold', 60) is None

    def test_the_best_attempt_wins_and_its_picture_too(self, rehearse):
        runner = rehearse(((9, 9, 9), {}), ((9, 9, 6), {'cfg': 5, 'new_picture': True}), ((9, 9, 7), {'cfg': 4, 'new_picture': True}),
                          ((9, 9, 3), {'cfg': 8}), ((9, 9, 2), {'cfg': 9}))
        assert runner.events('settled')[1]['beauty'] == 7 and runner.events('settled')[1]['reason'].startswith('Attempt 2 of 4')
        first, second = runner.tuned['all_settings']
        assert second['cfg'] == 5
        # the images of the best attempt are back in the run, and they were made with the picture that was kept
        noted = json.loads(runner.store.read_image('loop_img_000032.png').info['looper_settings'])
        assert noted['picture'] == 'morphs/000017-2.png' and noted['cfg'] == 5
        pixels = lambda path: np.asarray(Image.open(path))
        assert np.array_equal(pixels(second['picture']), pixels(runner.folder / 'morphs' / '000017-2.png'))

    def test_other_values_keep_the_picture_and_another_prompt_does_not(self, rehearse):
        drawn = lambda runner: sorted(p.name for p in (runner.folder / 'morphs').glob('000017*'))
        assert drawn(rehearse(((9, 9, 9), {}), ((9, 9, 5), {'zoom': 0.01}))) == ['000017.png']

    def test_another_prompt_draws_another_picture(self, rehearse):
        runner = rehearse(((9, 9, 9), {}), ((9, 9, 5), {'prompt': '(brown dog:1.3) character'}))
        assert sorted(p.name for p in (runner.folder / 'morphs').glob('000017*')) == ['000017-2.png', '000017.png']
        assert runner.tuned['all_settings'][1]['prompt'] == '(brown dog:1.3) character'

    def test_the_first_scene_keeps_its_picture_as_well(self, rehearse):
        """It is drawn from nothing, so the picture is its first image."""
        runner = rehearse(((9, 9, 5), {'zoom': 0.01}))
        first_drawn = Image.open(runner.folder / 'takes' / '001' / 'loop_img_000001.png')
        assert np.array_equal(np.asarray(Image.open(runner.tuned['all_settings'][0]['picture'])), np.asarray(first_drawn))
        assert [c.denoise_amt for c in runner.engine.calls][16] == 0.5, "the second attempt starts from it instead of drawing another"

    def test_a_wrong_picture_is_drawn_again_before_the_scene_is_played(self, rehearse):
        runner = rehearse(pictures=[(9, 9, None), (4, 9, 'a brown dog'), (8, 5, None), (8, 8, None)])
        assert [e['image'] for e in runner.events('restart')] == [17, 17] and len(runner.judge.questions) == 2
        assert 'goal 4, beauty 9, wrong: the hat. Prompt: the one the scene came with' in runner.judge.picture_questions[2]
        assert runner.judge.picture_questions[3].count('Prompt: a brown dog') == 2
        second = runner.tuned['all_settings'][1]
        assert second['prompt'] == 'a brown dog'
        pixels = lambda path: np.asarray(Image.open(path))
        assert np.array_equal(pixels(second['picture']), pixels(runner.folder / 'morphs' / '000017-3.png'))

    def test_takes_the_best_picture_if_none_is_right(self, rehearse):
        runner = rehearse(pictures=[(4, 9, 'one'), (7, 7, 'two'), (5, 5, 'three'), (3, 9, None)])
        assert len(runner.judge.picture_questions) == 5, "four for the first scene, and none for the one it went back to"
        assert runner.tuned['all_settings'][0]['prompt'] == 'one', "that is what the second picture was drawn from"
        pixels = lambda path: np.asarray(Image.open(path))
        assert np.array_equal(pixels(runner.tuned['all_settings'][0]['picture']), pixels(runner.folder / 'morphs' / '000001-first-2.png'))

    def test_what_to_avoid_comes_on_top_of_what_the_workflow_avoids(self, rehearse):
        runner = rehearse(pictures=[(4, 9, None, 'red fur'), (5, 9, None, 'orange fur')], sections=[{**SHOW[0], 'neg_prompt': 'text'}, SHOW[1]])
        first, second = runner.tuned['all_settings']
        assert (first['neg_prompt'], second['neg_prompt']) == ('orange fur, text', 'text')

    def test_finds_the_best_attempt_among_all_the_pictures(self, rehearse):
        """Pictures that were drawn again leave takes behind as well."""
        runner = rehearse(((9, 9, 7), {'prompt': 'worse', 'cfg': 5}), ((9, 9, 2), {}), pictures=[(9, 9, None), (2, 2, None), (2, 2, None), (9, 9, None)])
        kept = json.loads(runner.store.read_image('loop_img_000016.png').info['looper_settings'])
        assert kept['prompt'] == 'a cat' and runner.tuned['all_settings'][0]['cfg'] == 7
        assert runner.state.get_latest_image_index() == 32

    def test_leaves_flashes_alone(self, rehearse):
        runner = rehearse(sections=[SHOW[0], {'loop_iterations': 1, 'prompt': 'a flash', 'morph': 0}, SHOW[1]])
        assert [e['image'] for e in runner.events('settled')] == [1, 18]

    def test_stops_after_the_tries(self, rehearse):
        runner = rehearse(*[((9, 9, 3), {'cfg': 5 + i}) for i in range(3)], tries=2)
        assert len(runner.events('restart')) == 2 and len(runner.judge.questions) == 4

    def test_goes_on_if_the_judge_has_nothing_to_change(self, rehearse):
        assert not rehearse(((9, 9, 3), {})).events('restart')

    def test_the_long_run_uses_the_pictures(self, rehearse, make_loop):
        runner = rehearse()
        long_run = make_loop(runner.tuned['all_settings'])
        assert long_run.state.get_total_iterations() == 100 and long_run.state.has_input_image()

    def test_an_earlier_result_is_not_overwritten(self, rehearse, tmp_path):
        first = rehearse().supervisor.result
        again = apply_results(str(tmp_path / 'show.json'), {}, 'show_tuned')
        assert first.endswith('show_tuned.json') and again.endswith('show_tuned_2.json')

    def test_scenes_that_nobody_saw_stay_as_they_are(self, rehearse, monkeypatch):
        from supervisor.judge import JudgeError
        ask = FakeCritic.ask
        monkeypatch.setattr(FakeCritic, 'ask', lambda self, i, image, question, *rest: ask(self, i, image, question, *rest)
                            if 'latest is #32' in question else (_ for _ in ()).throw(JudgeError('gone')))
        first, second = rehearse().tuned['all_settings']
        assert first == SHOW[0] and 'picture' in second


class TestTune:
    @pytest.fixture
    def state(self, make_loop):
        lora = {'lora_path': 'x.safetensors', 'lora_strength': 0.8}
        return make_loop([{**SHOW[0], 'transforms': [{'name': 'kaleidoscope', 'segments': 6}, {'name': 'zoom_in_left', 'zoom_amt': 0.05}], 'loras': [lora]}]).state

    @pytest.mark.parametrize('wanted, expected', [
        ({'hold': 5, 'denoise': 0.1, 'cfg': 99}, {'hold': 0.45, 'denoise_amt': 0.4, 'cfg': 10}),
        ({'cfg': 7, 'denoise': 0.5, 'zoom': 0.05}, {}),
        ({'zoom': 0.02, 'drop_effects': ['kaleidoscope']}, {'transforms': [{'name': 'zoom_in_left', 'zoom_amt': 0.02}]}),
        ({'zoom': 0, 'rotate': 1, 'drop_effects': ['kaleidoscope']}, {'transforms': [{'name': 'rotate', 'angle': 1}]}),
        ({'styles': 0.5}, {'loras': [{'lora_path': 'x.safetensors', 'lora_strength': 0.4}]}),
        ({'prompt': ' a new cat ', 'avoid': 'dogs'}, {'prompt': 'a new cat', 'neg_prompt': 'dogs'}),
        ({'prompt': 'x' * 900}, {}),
    ])
    def test_values_become_changes_within_bounds(self, state, wanted, expected):
        assert tune(state, 0, {**NOTHING, **wanted}, {}) == expected

    def test_builds_on_what_was_changed_before(self, state):
        before = {'transforms': [{'name': 'zoom_in', 'zoom_amt': 0.02}], 'hold': 0.3}
        assert tune(state, 0, {**NOTHING, 'spiral': 0.1, 'hold': 0.3}, before) == {
            'transforms': [{'name': 'zoom_in', 'zoom_amt': 0.02}, {'name': 'spiral', 'strength': 0.1}]}


def test_the_guide_fits_into_a_request():
    """The judge has room for 8,000 tokens, answer and picture included."""
    assert 500 < len(GUIDE) < 6000
    assert all(name in SCHEMA['properties'] for name in KNOBS)
