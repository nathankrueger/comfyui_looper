import json
import logging
import os
import shutil
import time
import tqdm
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Optional
from dataclasses import fields
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from image_processing.animator import make_animation
from image_processing.morph import INSTANT_EFFECTS, MorphStep, check_morph, hold_on, pull_toward
from interactive.loop_state import LoopState, LoopStatus, RestartRequest, set_workflow_field
from utils.comfyui_client import is_connection_error
from utils.json_spec import SettingsManager, default_seed, LoopSettings
from image_processing.transforms import (
    AutomaticTransformParams, Transform, get_elaborated_transform_values, load_image_with_transforms, resolve_img_path
)
from utils.image_store import FilesystemImageStore, ImageStore, ZipImageStore
from utils.util import LOG_BASENAME, LOOP_IMG, get_log_filename, get_loop_img_filename

if TYPE_CHECKING:
    from supervisor.supervisor import Supervisor

logger = logging.getLogger(__name__)

RECONNECT_BACKOFF_SECS = 10
RECONNECT_MAX_BACKOFF_SECS = 60
UNATTENDED_GIVE_UP_SECS = 30 * 60
COMMAND_POLL_SECS = 0.25
SETTINGS_KEY = 'looper_settings'    # where a PNG has the settings it was made with

class WorkflowEngine:
    """
    Base class that can be overridden for different models
    """
    
    NAME = None
    DEFAULT_SETTING_DICT = {}

    # Denoise for a morph: enough to reach the new scene in one step, and enough to make one picture
    # out of a mixture of two without losing either
    MORPH_DESTINATION_DENOISE = 0.85
    MORPH_DENOISE = 0.5

    @classmethod
    def get_name(cls):
        return cls.NAME
    
    @classmethod
    def get_default_for_setting(cls, setting_name: str) -> Any:
        """
        Used to provide defaults
        """

        if setting_name in cls.DEFAULT_SETTING_DICT:
            return cls.DEFAULT_SETTING_DICT[setting_name]
        else:
            return None
    
    def apply_defaults(self, loopsettings: LoopSettings):
        """
        Fill in any unset settings with this engine's defaults
        """

        for setting in fields(loopsettings):
            value = getattr(loopsettings, setting.name)
            if value is None or value == []:
                default = self.get_default_for_setting(setting.name)
                if default is not None:
                    setattr(loopsettings, setting.name, default)

    def resize_images_for_model(self, input_path: str, output_paths: list[str]):
        """
        Used to appropriately resize images for a given model
        """

        # override me
        pass

    def create_blank_image_for_model(self, output_paths: list[str]):
        """
        Creates a blank image sized for the model. Used when no input image is provided.
        """

        # override me
        pass

    def setup(self):
        """
        Used for any 1-time setup
        """

        # override me
        return None

    def compute_iteration(self, image: Image.Image, loopsettings: LoopSettings) -> Image.Image:
        """
        Computes the next image based on the loopsettings, and the current image
        """

        # override me
        return None

def save_frame(
    image: Image.Image,
    loopsettings: LoopSettings,
    image_index: int,
    loop_img_path: str,
    image_store: ImageStore,
    log_file: IO[str],
) -> str:
    """
    Save a finished frame as both the working image and the numbered archive image,
    with its settings embedded in each PNG and appended to the log. Returns the settings JSON.
    """

    settings_json = loopsettings.to_json(indent=4)
    pnginfo = PngInfo()
    pnginfo.add_text(key=SETTINGS_KEY, value=settings_json, zip=False)

    os.makedirs(os.path.dirname(loop_img_path) or '.', exist_ok=True)
    image.save(loop_img_path, pnginfo=pnginfo, compress_level=0)

    filename = get_loop_img_filename(image_index)
    image_store.write_image(filename, image, png_info=pnginfo)

    log_file.write(f"{filename}:\n{settings_json}\n\n")
    log_file.flush()
    return settings_json

def open_run(
    engine: WorkflowEngine,
    json_file: str,
    output_folder: str,
    input_img: str | None,
    animation_params: dict[str, str],
    use_zip: bool,
    loop_img_path: str = LOOP_IMG,
    morph: int | None = None,
) -> tuple[LoopState, ImageStore]:
    """
    Set up the folder of a new run: a copy of the workflow, which will also hold any changes made
    along the way, and the starting image, if there is one. `morph` is the number of images over
    which one scene turns into the next, for scenes that do not say it themselves.
    """
    if morph is not None:
        check_morph(morph)

    sm = SettingsManager(json_file, animation_params)
    sm.validate()

    os.makedirs(output_folder, exist_ok=True)
    workflow_copy = os.path.join(output_folder, os.path.basename(json_file))
    if not (os.path.exists(workflow_copy) and os.path.samefile(json_file, workflow_copy)):
        shutil.copy2(json_file, workflow_copy)
    if morph is not None:
        # Keep it with the run, so that it is the same when the run is opened again
        json_file = workflow_copy
        set_workflow_field(json_file, 'morph', morph)
        sm = SettingsManager(json_file, animation_params)

    if input_img is None and (picture := sm.workflow.all_settings[0].picture):
        input_img = resolve_img_path(picture)

    image_store = ZipImageStore(output_folder) if use_zip else FilesystemImageStore(output_folder)
    os.makedirs(os.path.dirname(loop_img_path), exist_ok=True)
    if input_img is None:
        engine.create_blank_image_for_model([loop_img_path])
    else:
        engine.resize_images_for_model(input_img, [loop_img_path])
        image_store.import_from_path(loop_img_path, get_loop_img_filename(0))

    state = LoopState(sm.get_total_iterations(), output_folder, no_input_image=input_img is None)
    state.init_pre_elaborated(sm, json_file)
    state.events.add('start', total=sm.get_total_iterations())
    return state, image_store

def open_log(output_folder: str) -> IO[str]:
    return open(os.path.join(output_folder, get_log_filename(LOG_BASENAME)), 'a', encoding='utf-8')

def _draw_destination(engine: WorkflowEngine, morph: MorphStep, state: LoopState, image_store: ImageStore) -> str:
    """
    Draw the picture that a morph leads to: the last image before it, turned into the new scene in
    one step. Returns where it is kept, in the run folder.
    """
    settings = state.get_frame_settings(morph.start)
    engine.apply_defaults(settings)
    settings.denoise_amt = engine.MORPH_DESTINATION_DENOISE
    settings.transforms = []
    settings.seed = default_seed()
    before = image_store.read_image(get_loop_img_filename(morph.start)).convert('RGB')
    destination = engine.compute_iteration(before, settings)

    # Earlier ones are kept, since a take may come back
    folder = Path(state.get_output_folder())
    (folder / 'morphs').mkdir(exist_ok=True)
    name, number = f'morphs/{morph.start + 1:06}.png', 1
    while (folder / name).exists():
        number += 1
        name = f'morphs/{morph.start + 1:06}-{number}.png'
    destination.save(folder / name, compress_level=1)
    return name

def _find_picture(engine: WorkflowEngine, iter: int, state: LoopState, image_store: ImageStore) -> Optional[str]:
    """
    Where the picture is that the scene leads to and then holds on to: given in the workflow, or
    drawn for its morph. Every image notes it for the next one. None for a scene that just starts.
    """
    start = state.get_picture_start(iter)
    if given := state.get_given_picture(start):
        return given
    if iter > start:
        noted = json.loads(image_store.read_image(get_loop_img_filename(iter)).info.get(SETTINGS_KEY, '{}')).get('picture')
        if noted:
            return noted
    morph = state.get_morph(iter)
    return _draw_destination(engine, morph, state, image_store) if morph is not None else None

def _open_picture(name: str, state: LoopState) -> Image.Image:
    in_run = os.path.join(state.get_output_folder(), name)
    with Image.open(in_run if os.path.exists(in_run) else resolve_img_path(name)) as picture:
        return picture.convert('RGB')

def _run_iteration(
    engine: WorkflowEngine,
    iter: int,
    loop_img_path: str,
    log_file: IO[str],
    state: LoopState,
    image_store: ImageStore,
    rerolling: bool = False,
) -> bool:
    """
    Compute one frame. Returns False if it was discarded because of something that happened in
    the meantime. `rerolling` is for the first frame after a restart, which gets a new seed and is
    kept even if the loop is paused, so that pausing right after a restart still shows the result.
    """
    loopsettings = state.begin_frame(iter)

    loopsettings.picture = _find_picture(engine, iter, state, image_store)
    if iter == 0 and not state.has_input_image():
        if loopsettings.picture:
            _open_picture(loopsettings.picture, state).save(loop_img_path, compress_level=0)
        else:
            loopsettings.denoise_amt = 1.0      # draw it from nothing

    # A seed set in the workflow is for the first frame of its section. Every other frame gets a
    # new one, because feeding an image back through the same noise again and again burns that
    # noise into it. A seed the user set on this exact frame always wins.
    first_of_section = iter == loopsettings.offset and not rerolling
    if not first_of_section and not state.is_field_overridden(iter, 'seed'):
        loopsettings.seed = default_seed()
    engine.apply_defaults(loopsettings)

    auto_params = AutomaticTransformParams(
        n=iter, offset=loopsettings.offset, total_n=state.get_total_iterations(),
        wavefile=state.get_settings_manager().get_wavefile()
    )
    morph = state.get_morph(iter)
    loopsettings.transforms = get_elaborated_transform_values(loopsettings.transforms, auto_params)
    image, _ = load_image_with_transforms(
        image_path=loop_img_path,
        transforms=[t for t in loopsettings.transforms if morph is None or t['name'] not in INSTANT_EFFECTS],
        auto_params=auto_params
    )

    if morph is not None:
        destination = _open_picture(loopsettings.picture, state)
        # It goes through the effects of the scene too, or they would hit it all at once afterwards
        destination = Transform.apply_transformations(destination, loopsettings.transforms, auto_params)
        image = pull_toward(image, destination, morph.step, morph.length, seed=morph.start)
        if 'denoise_amt' not in state.get_overridden_frames().get(iter, []):
            loopsettings.denoise_amt = engine.MORPH_DENOISE

    elif loopsettings.hold:
        start = state.get_picture_start(iter)
        if loopsettings.picture:
            image = hold_on(image, _open_picture(loopsettings.picture, state), loopsettings.hold)
        elif iter > start:      # it just started, so its first image is what it looks like
            image = hold_on(image, image_store.read_image(get_loop_img_filename(start + 1)), loopsettings.hold)

    result_image = engine.compute_iteration(image, loopsettings)
    if not state.end_frame(keep_if_paused=rerolling):
        return False

    settings_json = save_frame(result_image, loopsettings, iter + 1, loop_img_path, image_store, log_file)
    state.set_latest_image_index(iter + 1)
    state.store_settings(iter, settings_json)
    return True

def _archive_take(image_store: ImageStore, state: LoopState, first_image: int, overrides: dict[str, dict]) -> dict[str, int]:
    """
    Move this image and all later ones to the next free folder in takes/, with a note of the
    changes that were in force. The full settings of each image are in its PNG. Returns the take
    number and how many images it has.
    """
    later = {get_loop_img_filename(i) for i in range(first_image, state.get_total_iterations() + 1)}
    images = sorted(later.intersection(image_store.list_images()))
    if not images:
        return {}
    takes = Path(state.get_output_folder()) / 'takes'
    number = 1 + max((int(p.name) for p in takes.glob('*') if p.name.isdigit()), default=0)
    folder = takes / f'{number:03}'
    folder.mkdir(parents=True)
    note = folder / 'take.json'
    try:
        note.write_text(json.dumps({'first_image': first_image, 'images': len(images), **overrides}, indent=4), encoding='utf-8')
        image_store.move_images(images, str(folder))
    except OSError:
        note.unlink(missing_ok=True)
        folder.rmdir()
        raise
    return {'take': number, 'images': len(images)}

def _restart(
    request: RestartRequest,
    engine: WorkflowEngine,
    loop_img_path: str,
    log_file: IO[str],
    state: LoopState,
    image_store: ImageStore,
) -> int:
    """
    Go back so that the requested image is the next to be generated: move it and every later image
    to takes/, and make the image before it the working image. Returns the iteration to run next.
    Raises OSError, with all images still in place, if that is not possible.
    """
    redo_iter = request.image - 1
    prev_filename = get_loop_img_filename(request.image - 1)
    from_scratch = request.image == 1 and not state.has_input_image()
    if not from_scratch and not image_store.has_image(prev_filename):
        raise FileNotFoundError(f"{prev_filename} is missing")

    take = _archive_take(image_store, state, request.image, request.overrides_before)
    if from_scratch:
        engine.create_blank_image_for_model([loop_img_path])
    else:
        image_store.copy_image_to_path(prev_filename, loop_img_path)

    state.clear_timestamps_from(redo_iter)
    state.clear_settings_from(redo_iter)
    # Update these before regenerating so the UI knows the valid range
    state.set_latest_image_index(request.image - 1)
    state.set_current_iteration(redo_iter)

    state.events.add('restart', image=request.image, **take, **request.details)
    log_file.write(f"[RESTART from image {request.image}]\n")
    log_file.flush()
    return redo_iter

def _restore(
    request: RestartRequest,
    loop_img_path: str,
    log_file: IO[str],
    state: LoopState,
    image_store: ImageStore,
) -> int:
    """
    Bring back the images of a take. The ones they replace become the newest take. Returns the
    iteration to run next. Raises OSError if that is not possible: no image is lost, but the run
    may then end at the last image before the take.
    """
    folder = Path(state.get_output_folder()) / 'takes' / f'{request.restore_take:03}'
    images = sorted(p.name for p in folder.glob('*.png'))
    if not images:
        raise FileNotFoundError(f"take {request.restore_take} has no images")

    replaced = _archive_take(image_store, state, request.image, request.overrides_before)
    latest = request.image - 1
    try:
        for name in images:
            image_store.import_from_path(str(folder / name), name)
            latest += 1
        image_store.copy_image_to_path(images[-1], loop_img_path)
    finally:
        state.clear_timestamps_from(request.image - 1)
        state.clear_settings_from(request.image - 1)
        state.set_latest_image_index(latest)
        state.set_current_iteration(latest)
    shutil.rmtree(folder)

    state.events.add('restore', image=request.image, restored=request.restore_take, images=len(images),
                     take=replaced.get('take'), **request.details)
    log_file.write(f"[RESTORED take {request.restore_take}: images {request.image} to {latest}]\n")
    log_file.flush()
    return latest

def _wait_unless_commanded(state: LoopState, seconds: float):
    """Sleep, but return early if a stop, restart or pause comes in."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and not state.has_pending_command():
        time.sleep(COMMAND_POLL_SECS)

def looper_main(
    engine: WorkflowEngine,
    loop_img_path: str,
    animation_file: str | None,
    animation_type: str,
    log_file: IO[str],
    state: LoopState,
    image_store: ImageStore,
    start_iter: int = 0,
    unattended: bool = False,
    supervisor: 'Supervisor | None' = None,
):
    """
    Make every image of a run, then the animation.

    Normally someone is there to control the loop through `state`. It then waits for commands
    once it is done, and pauses on errors so that they can be fixed. With `unattended` it returns
    when it is done and raises errors.

    A `supervisor` gets to look at the images between iterations, and controls the loop through
    `state` like anyone else.
    """
    sm = state.get_settings_manager()
    for warning in sm.get_warnings():
        print(f'Warning: {warning}')

    progress = tqdm.tqdm(total=state.get_total_iterations(), initial=start_iter, disable=not unattended)

    def report_problem(message: str, image: int | None = None):
        state.set_warning(message)
        state.events.add('problem', image=image, message=message)
        log_file.write(f"[ERROR] {message}\n")
        log_file.flush()

    try:
        engine.setup()
        total_iter = state.get_total_iterations()
        iter = start_iter
        rerolling = False       # the next frame is the first one after a restart
        finished = False        # the end has been reached and the animation written
        backoff = RECONNECT_BACKOFF_SECS
        offline_since = None

        # Commands are handled in one place, here at the top, so a stop, restart or pause
        # works the same whether the loop is running, retrying, paused or finished.
        while not state.is_stop_requested():
            request = state.get_and_clear_restart_request()
            if request is not None:
                restoring = request.restore_take is not None
                try:
                    if restoring:
                        iter = _restore(request, loop_img_path, log_file, state, image_store)
                    else:
                        iter = _restart(request, engine, loop_img_path, log_file, state, image_store)
                except OSError as e:
                    # No image is lost, so the run can carry on
                    what = f"bring back take {request.restore_take}" if restoring else f"restart from image {request.image}"
                    report_problem(f"Cannot {what}: {e}", request.image)
                    if restoring:
                        iter = state.get_latest_image_index()
                    state.pause()
                    continue
                rerolling, finished = not restoring, False
                backoff = RECONNECT_BACKOFF_SECS

            # The supervisor looks before the next image is made from this one, also at the very
            # last. True means that there is something new to act on, from it or from the user.
            if supervisor is not None and not finished and state.get_status() == LoopStatus.RUNNING:
                if supervisor.review(iter):
                    continue

            if iter >= total_iter:
                if not finished:
                    finished = True
                    if supervisor is not None:
                        supervisor.close()
                    state.set_status(LoopStatus.COMPLETED)
                    state.events.add('complete')
                    if animation_file is not None:
                        try:
                            _write_animation(
                                image_store, os.path.join(state.get_output_folder(), animation_file),
                                animation_type, sm.animation_params)
                        except Exception as e:
                            if unattended:
                                raise
                            logger.exception("Could not write the animation")
                            report_problem(f"The animation could not be written: {e or type(e).__name__}")
                if unattended:
                    return
                time.sleep(COMMAND_POLL_SECS)
                continue

            if not state.mark_running():
                state.wait_if_paused()
                continue

            state.set_current_iteration(iter)
            state.mark_iteration_start()
            try:
                saved = _run_iteration(engine, iter, loop_img_path, log_file, state, image_store, rerolling)
            except Exception as e:
                if is_connection_error(e):
                    # ComfyUI is unreachable (e.g. laptop sleep). Keep trying until it is back.
                    msg = f"Connection lost, retrying in {backoff}s..."
                    logger.warning("Iteration %d: %s — %s", iter, msg, e)
                    state.set_warning(msg)
                    log_file.write(f"[WARNING] {msg} {e}\n")
                    log_file.flush()
                    if offline_since is None:
                        offline_since = time.monotonic()
                        state.events.add('problem', image=iter + 1, message='Lost the connection to ComfyUI')
                    if unattended and time.monotonic() - offline_since >= UNATTENDED_GIVE_UP_SECS:
                        raise
                    _wait_unless_commanded(state, backoff)
                    backoff = min(backoff * 2, RECONNECT_MAX_BACKOFF_SECS)
                    continue
                if unattended:
                    raise
                # Trying again would fail the same way. Pause so the settings can be fixed.
                logger.exception("Image %d failed", iter + 1)
                report_problem(f"Image {iter + 1} failed: {e or type(e).__name__}", iter + 1)
                state.pause()
                continue

            state.set_warning(None)
            backoff = RECONNECT_BACKOFF_SECS
            offline_since = None
            if saved:
                state.mark_iteration_complete()
                progress.update()
                rerolling = False
                iter += 1

        state.set_status(LoopStatus.STOPPED)
        state.events.add('stop')

    except Exception as e:
        state.set_error(str(e))
        state.events.add('problem', message=f'The run ended: {e or type(e).__name__}')
        raise
    finally:
        progress.close()
        if supervisor is not None:
            supervisor.close()

def _write_animation(image_store: ImageStore, output_path: str, animation_type: str, animation_params: dict[str, str]):
    anim_folder, needs_cleanup = image_store.get_paths_for_animation()
    try:
        make_animation(type=animation_type, input_folder=anim_folder, output_animation=output_path, params=animation_params)
    finally:
        if needs_cleanup:
            shutil.rmtree(anim_folder, ignore_errors=True)
