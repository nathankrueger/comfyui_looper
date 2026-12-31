"""Tests for turning one scene into the next over several images."""

import json

import cv2

import numpy as np
import pytest
from PIL import Image

from image_processing.morph import PLACE, MorphStep, _mix, _move_back, check_morph, hold_on, pull_toward
from interactive.loop_state import LoopState, LoopStatus
from tests.conftest import FakeEngine, make_test_image
from utils.json_spec import SettingsManager, parse_overrides
from workflow.looper_workflow import WorkflowEngine, open_run

CAT_DOG = [{'loop_iterations': 6, 'prompt': 'a cat', 'denoise_amt': 0.6}, {'loop_iterations': 10, 'prompt': 'a dog', 'denoise_amt': 0.7}]
DESTINATION, ON_THE_WAY = WorkflowEngine.MORPH_DESTINATION_DENOISE, WorkflowEngine.MORPH_DENOISE


def _picture(seed):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 255, (64, 64, 3), dtype=np.uint8))


class TestPullToward:
    def test_arrives_evenly_and_completely(self):
        old, new = Image.new('RGB', (128, 128), (200, 0, 0)), Image.new('RGB', (128, 128), (0, 0, 200))
        image, blue = old, []
        for step in range(1, 9):
            image = pull_toward(image, new, step, 8)
            blue.append(np.asarray(image)[..., 2].mean() / 200)
        gains = np.diff([0, *blue])
        assert (gains > 0.03).all() and gains.max() < 0.25, "no image takes a big step"
        assert blue[-1] > 0.9

    def test_keeps_the_contrast(self):
        old, new = _picture(1), _picture(2)
        mixed = np.asarray(pull_toward(old, new, 4, 8), float)
        assert mixed.std() > 0.9 * np.asarray(old, float).std(), "averaging would leave about 0.8"

    def test_the_destination_may_have_another_size(self):
        assert pull_toward(_picture(1), Image.new('RGB', (32, 48)), 1, 2).size == (64, 64)


class TestHoldOn:
    def test_brings_back_colors_and_contrast(self):
        rng = np.random.default_rng(0)
        picture = Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
        faded = Image.fromarray(np.dstack([rng.integers(200, 230, (64, 64)), rng.integers(200, 230, (64, 64)), np.full((64, 64), 20)]).astype(np.uint8))
        off = lambda image: np.abs(np.asarray(image, float).mean((0, 1)) - np.asarray(picture, float).mean((0, 1))).max()
        held = hold_on(faded, picture, 0.25)
        contrast = lambda image: np.asarray(image, float).std((0, 1)).min()
        assert off(held) < 0.5 * off(faded) and contrast(held) > 0.5 * contrast(picture) > contrast(faded)

    def test_a_loop_settles_instead_of_drifting(self):
        """However long it runs, and however strong the drift."""
        picture, image = _picture(1), _picture(1)
        for _ in range(60):
            yellower = np.asarray(image, float) * 0.95 + np.array([12, 12, 0])
            image = hold_on(Image.fromarray(np.clip(yellower, 0, 255).astype(np.uint8)), picture, 0.25)
        assert np.abs(np.asarray(image, float).mean((0, 1)) - np.asarray(picture, float).mean((0, 1))).max() < 12

    def test_fine_detail_follows_a_scene_that_zoomed_and_drifted(self):
        """Mixed in where they were, the picture's lines drew a second face, and eyes got several pupils."""
        rng = np.random.default_rng(3)
        picture = Image.fromarray(rng.integers(0, 255, (24, 24, 3), dtype=np.uint8)).resize((256, 256), Image.Resampling.BICUBIC)
        zoomed = picture.crop((40, 30, 216, 206)).resize((256, 256), Image.Resampling.BICUBIC)
        moved = _move_back(zoomed, picture, PLACE * 0.5)
        fine = lambda image: (lambda a: a - cv2.GaussianBlur(a, (0, 0), 4))(np.asarray(image, np.float32))
        error = lambda image: np.abs(fine(image) - fine(moved))[24:-24, 24:-24].mean()
        assert error(hold_on(zoomed, picture, 0.5)) < 0.7 * error(_mix(moved, picture, np.float32(0.5)))

    def test_where_things_are_stays_with_the_picture(self):
        """That pulls the zoom back: without it, the subject grows out of the frame."""
        picture = Image.new('RGB', (256, 256), 'black')
        picture.paste((255, 255, 255), (96, 96, 160, 160))
        zoomed = picture.crop((64, 64, 192, 192)).resize((256, 256))
        held = np.asarray(hold_on(zoomed, picture, 1.0).convert('L'), float)
        assert held[:40, :40].mean() < 0.5 * np.asarray(zoomed.convert('L'), float)[:40, :40].mean() or held[:40, :40].mean() < 60

    def test_more_brings_back_more_and_none_changes_nothing(self):
        image, picture = _picture(1), _picture(2)
        distance = lambda amount: np.abs(np.asarray(hold_on(image, picture, amount), float) - np.asarray(picture, float)).mean()
        assert distance(0) > distance(0.2) > distance(0.5) > distance(1)
        assert np.abs(np.asarray(hold_on(image, picture, 0), float) - np.asarray(image, float)).mean() < 2


@pytest.mark.parametrize('value', [1, -1, 101, 2.5, '8', True])
def test_bad_lengths_are_refused(value):
    with pytest.raises(ValueError):
        check_morph(value)


class TestWhereItIs:
    def make(self, tmp_path, sections, morph=4, first_image=False):
        path = tmp_path / 'w.json'
        path.write_text(json.dumps({'version': 1, 'all_settings': sections, **({} if morph is None else {'morph': morph})}))
        sm = SettingsManager(str(path), {})
        sm.validate()
        state = LoopState(sm.get_total_iterations(), str(tmp_path), no_input_image=not first_image)
        state.init_pre_elaborated(sm, str(path))
        return state

    def lengths(self, state):
        """How far along each image is, as "step/length"."""
        found = [state.get_morph(i) for i in range(state.get_total_iterations())]
        return ' '.join(f'{m.step}/{m.length}' if m else '-' for m in found)

    def test_begins_with_every_new_prompt(self, tmp_path):
        state = self.make(tmp_path, CAT_DOG)
        assert self.lengths(state) == '- - - - - - 1/4 2/4 3/4 4/4 - - - - - -'
        assert state.get_morph(7) == MorphStep(start=6, step=2, length=4)

    def test_off_unless_asked_for(self, tmp_path):
        assert self.lengths(self.make(tmp_path, CAT_DOG, morph=None)) == ' '.join('-' * 16)

    def test_a_scene_can_have_its_own_length(self, tmp_path):
        scenes = [CAT_DOG[0], {**CAT_DOG[1], 'morph': 2}, {'loop_iterations': 4, 'prompt': 'a cow', 'morph': 0}]
        assert self.lengths(self.make(tmp_path, scenes)) == '- - - - - - 1/2 2/2 - - - - - - - - - - - -'

    def test_spans_the_scenes_of_a_kick(self, tmp_path):
        """A scene of one image with a high denoise was how a change of scene used to be forced."""
        scenes = [CAT_DOG[0], {'loop_iterations': 1, 'prompt': 'a dog', 'denoise_amt': 0.8}, {'loop_iterations': 5, 'denoise_amt': 0.6}]
        assert self.lengths(self.make(tmp_path, scenes)) == '- - - - - - 1/4 2/4 3/4 4/4 - -'

    def test_ends_where_the_next_one_begins(self, tmp_path):
        scenes = [CAT_DOG[0], {'loop_iterations': 2, 'prompt': 'a dog'}, {'loop_iterations': 1, 'prompt': 'a cow'}, {'loop_iterations': 5, 'prompt': 'a fox'}]
        assert self.lengths(self.make(tmp_path, scenes)) == '- - - - - - 1/2 2/2 - 1/4 2/4 3/4 4/4 -'

    def test_a_changed_prompt_begins_one_too(self, tmp_path):
        state = self.make(tmp_path, CAT_DOG)
        state.apply_scene_override(11, {'prompt': 'a wolf'})
        assert state.get_morph(12) == MorphStep(11, 2, 4)
        state.apply_frame_override(3, {'prompt': 'a lion'})
        assert state.get_morph(3) is None, "a prompt for a single image is not a new scene"

    def test_can_be_asked_for_anywhere(self, tmp_path):
        state = self.make(tmp_path, CAT_DOG, morph=None)
        state.apply_scene_override(12, {'morph': 3})
        assert state.get_morph(13) == MorphStep(12, 2, 3)
        assert self.lengths(state).count('/') == 3

    @pytest.mark.parametrize('first_image, expected', [(True, MorphStep(0, 1, 3)), (False, None)])
    def test_the_first_image_has_only_the_starting_image_to_come_from(self, tmp_path, first_image, expected):
        state = self.make(tmp_path, CAT_DOG, first_image=first_image)
        assert state.get_morph(0) is None
        state.apply_scene_override(0, {'morph': 3})
        assert state.get_morph(0) == expected

    def test_checked_like_any_other_setting(self, tmp_path):
        with pytest.raises(ValueError, match='morph'):
            self.make(tmp_path, CAT_DOG, morph=1)
        with pytest.raises(ValueError, match='morph'):
            parse_overrides(self.make(tmp_path, CAT_DOG).get_settings_manager(), 3, {'morph': 1}, for_section=True)


class TestInTheLoop:
    @pytest.fixture
    def morphing(self, make_loop):
        def make(**changes):
            return make_loop([CAT_DOG[0], {**CAT_DOG[1], 'morph': 4, **changes}])
        return make

    def denoise(self, runner):
        return [c.denoise_amt for c in runner.engine.calls]

    def test_draws_the_destination_first_and_then_goes_there(self, morphing):
        runner = morphing().finish()
        assert self.denoise(runner) == [1.0] + [0.6] * 5 + [DESTINATION] + [ON_THE_WAY] * 4 + [0.7] * 6
        destination, *way = runner.engine.calls[6:11]
        assert destination.prompt == 'a dog' and not destination.transforms
        assert {c.prompt for c in way} == {'a dog'}
        assert len(runner.store.list_images()) == 16, "the destination is not an image of the run"
        assert (runner.folder / 'morphs' / '000007.png').exists()
        assert len(set(runner.frame_seeds())) == 16

    def test_the_picture_moves_toward_the_destination(self, morphing):
        runner = morphing()
        seen = []
        def draw(image, settings):
            seen.append(image.getpixel((32, 32)))
            runner.engine.calls.append(settings)
            return make_test_image('blue') if settings.denoise_amt == DESTINATION else image if len(seen) > 6 else make_test_image('red')
        runner.engine.compute_iteration = draw
        runner.finish()
        assert seen[6][0] > 250, "the destination is made from the last image of the scene before"
        assert seen[-1][2] > 200 and seen[-1][0] < 60
        between = [np.asarray(runner.store.read_image(f'loop_img_{i:06}.png'))[..., 2].mean() for i in range(6, 12)]
        assert between == sorted(between) and between[0] == 0

    def test_the_destination_goes_through_the_effects_too(self, morphing, monkeypatch):
        """Otherwise a kaleidoscope, say, would fold it up right after the morph."""
        seen = []
        monkeypatch.setattr('workflow.looper_workflow.pull_toward', lambda image, destination, *_, **__: seen.append(destination) or image)
        runner = morphing(transforms=[{'name': 'pan', 'dx': 8, 'dy': 0}])
        runner.engine.compute_iteration = lambda image, settings: _picture(1)
        runner.finish()
        assert len(seen) == 4 and all(np.any(np.asarray(d) != np.asarray(_picture(1))) for d in seen)

    def test_an_effect_that_changes_everything_at_once_comes_with_the_destination(self, morphing, monkeypatch):
        """Or the first image of the morph would be a cut."""
        pulled = []
        monkeypatch.setattr('workflow.looper_workflow.pull_toward', lambda image, destination, *_, **__: pulled.append((image, destination)) or image)
        mirror = {'name': 'mirror', 'mode': 'left_to_right'}
        runner = morphing(transforms=[mirror])
        drawn = []
        def draw(image, settings):
            drawn.append(image)
            runner.engine.calls.append(settings)
            return _picture(1)
        runner.engine.compute_iteration = draw
        runner.finish()
        same = lambda a, b: np.array_equal(np.asarray(a.convert('RGB')), np.asarray(b))
        assert all(same(image, _picture(1)) and not same(destination, _picture(1)) for image, destination in pulled)
        assert not same(drawn[11], _picture(1)), "after the morph it works as always"
        assert runner.engine.calls[8].transforms == [mirror], "and the image's settings say so"

    def test_a_reroll_in_the_middle_keeps_the_destination(self, morphing):
        runner = morphing().finish()
        runner.engine.calls.clear()
        runner.state.request_restart(9)
        runner.wait(lambda: len(runner.engine.calls) == 8 and runner.state.get_status() == LoopStatus.COMPLETED)
        assert DESTINATION not in self.denoise(runner)

    @pytest.mark.parametrize('image', [7, 5])
    def test_a_reroll_of_the_change_draws_another_destination(self, morphing, image):
        runner = morphing()
        runner.finish()
        runner.engine.color = 'green'
        runner.engine.calls.clear()
        runner.state.request_restart(image)
        runner.wait(lambda: len(runner.engine.calls) == 16 - image + 2 and runner.state.get_status() == LoopStatus.COMPLETED)
        assert self.denoise(runner).count(DESTINATION) == 1

    def test_a_changed_scene_draws_another_destination(self, morphing):
        runner = morphing().finish()
        runner.engine.calls.clear()
        runner.state.request_restart(7, scene_overrides={'cfg': 3})
        runner.wait(lambda: len(runner.engine.calls) == 11 and runner.state.get_status() == LoopStatus.COMPLETED)
        assert runner.engine.calls[0].denoise_amt == DESTINATION and runner.engine.calls[0].cfg == 3

    def test_a_denoise_set_for_one_image_wins(self, morphing):
        runner = morphing()
        runner.state.apply_frame_override(7, {'denoise_amt': 0.33})
        runner.finish()
        assert self.denoise(runner)[7:11] == [ON_THE_WAY, 0.33, ON_THE_WAY, ON_THE_WAY]

    @pytest.fixture
    def held(self, monkeypatch):
        """What each image was held to, by the color of the picture and the amount."""
        found = []
        name = lambda picture: {(255, 0, 0): 'red', (0, 0, 255): 'blue'}[picture.getpixel((5, 5))]
        monkeypatch.setattr('workflow.looper_workflow.hold_on', lambda image, picture, amount: found.append((name(picture), amount)) or image)
        return found

    def test_holds_on_to_the_picture_of_the_scene(self, make_loop, held):
        runner = make_loop([{**CAT_DOG[0], 'hold': 0.2}, {**CAT_DOG[1], 'morph': 4, 'hold': '0.1 + 0.1*(n-offset)/10'}])
        draw = runner.engine.compute_iteration
        runner.engine.compute_iteration = lambda image, s: draw(image, s) and make_test_image('blue' if s.denoise_amt == DESTINATION else 'red')
        runner.finish()
        first, second = held[:5], held[5:]
        assert first == [('red', 0.2)] * 5, "its first image, which itself has nothing to hold on to"
        assert [picture for picture, _ in second] == ['blue'] * 6, "where the morph led, and not during the morph"
        assert [round(amount, 2) for _, amount in second] == [0.14, 0.15, 0.16, 0.17, 0.18, 0.19]

    def test_a_scene_without_a_morph_holds_on_to_its_first_image(self, make_loop, held):
        runner = make_loop([{**CAT_DOG[0], 'hold': 0.2}, {'loop_iterations': 1, 'prompt': 'a dog'}, {'loop_iterations': 4, 'cfg': 5}])
        assert [runner.state.get_picture_start(i) for i in range(11)] == [0] * 6 + [6] * 5
        draw = runner.engine.compute_iteration
        runner.engine.compute_iteration = lambda image, s: draw(image, s) and make_test_image('blue' if len(runner.engine.calls) == 7 else 'red')
        runner.finish()
        assert held[5:] == [('blue', 0.2)] * 4

    def test_a_picture_in_the_workflow_is_used_as_it_is(self, make_loop, held, tmp_path):
        """Nothing is drawn for it, and the first scene starts from its own."""
        red, blue = str(tmp_path / 'red.png'), str(tmp_path / 'blue.png')
        make_test_image('red').save(red), make_test_image('blue').save(blue)
        runner = make_loop([{**CAT_DOG[0], 'hold': 0.2, 'picture': red}, {**CAT_DOG[1], 'morph': 4, 'picture': blue}])
        assert runner.state.has_input_image()
        runner.finish()
        assert DESTINATION not in self.denoise(runner) and self.denoise(runner)[0] == 0.6
        assert held == [('red', 0.2)] * 6 + [('blue', 0.2)] * 6

    def test_a_missing_picture_is_refused(self, make_loop):
        with pytest.raises(AssertionError, match='nowhere.png'):
            make_loop([{**CAT_DOG[0], 'picture': 'nowhere.png'}])

    def test_a_scene_changed_to_show_something_else_leaves_its_picture(self, make_loop, held, tmp_path):
        blue = str(tmp_path / 'blue.png')
        make_test_image('blue').save(blue)
        runner = make_loop([CAT_DOG[0], {**CAT_DOG[1], 'morph': 4, 'hold': 0.2, 'picture': blue}])
        runner.state.apply_scene_override(6, {'prompt': 'a wolf'})
        runner.finish()
        assert self.denoise(runner).count(DESTINATION) == 1 and held == [('red', 0.2)] * 6

    def test_a_take_brings_its_picture_back(self, make_loop, held):
        """What it holds on to belongs to the images, not to the last thing that was drawn."""
        runner = make_loop([CAT_DOG[0], {**CAT_DOG[1], 'morph': 4, 'hold': 0.2}])
        colors = iter(['blue', 'red'])
        draw = runner.engine.compute_iteration
        runner.engine.compute_iteration = lambda image, s: draw(image, s) and make_test_image(next(colors) if s.denoise_amt == DESTINATION else 'red')
        done = lambda: runner.state.get_status() == LoopStatus.COMPLETED
        runner.finish()
        runner.state.request_restart(7)
        runner.wait(lambda: len(held) == 12 and done())
        runner.state.request_restore(1)
        runner.wait(lambda: runner.state.get_latest_image_index() == 16 and done() and not runner.state.has_pending_command())
        held.clear()
        runner.state.request_restart(12)
        runner.wait(lambda: len(held) == 5 and done())
        assert held == [('blue', 0.2)] * 5
        assert sorted(p.name for p in (runner.folder / 'morphs').iterdir()) == ['000007-2.png', '000007.png']

    def test_off_unless_asked_for_in_the_workflow(self, make_loop, held):
        make_loop(CAT_DOG).finish()
        assert not held

    @pytest.mark.parametrize('value', [-0.1, 1.5, 'n/0', [1]])
    def test_a_bad_hold_is_refused(self, make_loop, value):
        with pytest.raises(Exception):
            make_loop([{**CAT_DOG[0], 'hold': value}])
        with pytest.raises(ValueError, match='hold'):
            parse_overrides(make_loop(CAT_DOG).state.get_settings_manager(), 3, {'hold': value}, for_section=True)

    def test_a_reopened_run_goes_on_the_same_way(self, tmp_path):
        path = tmp_path / 'w.json'
        path.write_text('{\n    // a comment\n    "version": 1,\n    "all_settings": ' + json.dumps(CAT_DOG) + '\n}')
        state, _ = open_run(FakeEngine(), str(path), str(tmp_path / 'out'), None, {}, False, str(tmp_path / 'l.png'), morph=5)
        assert state.get_morph(6).length == 5
        state.apply_scene_override(2, {'cfg': 4})
        state.persist_overrides()
        kept = tmp_path / 'out' / 'w.json'
        assert '// a comment' in kept.read_text() and SettingsManager(str(kept), {}).workflow.morph == 5
        assert '"morph"' not in path.read_text(), "the workflow itself is left alone"
