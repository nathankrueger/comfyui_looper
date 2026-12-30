import os
import shutil
import time
import logging
from typing import IO

from image_processing.animator import make_animation
from utils.json_spec import SettingsManager, default_seed
from image_processing.transforms import load_image_with_transforms, AutomaticTransformParams
from utils.comfyui_client import is_connection_error
from utils.image_store import ImageStore
from utils.util import get_loop_img_filename
from workflow.looper_workflow import WorkflowEngine, save_frame
from interactive.loop_state import LoopState, LoopStatus

logger = logging.getLogger(__name__)

RECONNECT_BACKOFF_SECS = 10
RECONNECT_MAX_BACKOFF_SECS = 60
COMMAND_POLL_SECS = 0.25


def _choose_seed(state: LoopState, iter: int, seed: int, used_seeds: dict[int, int], force_new: bool) -> int:
    """
    Pick the seed for a frame. A seed set in the workflow applies to one frame only; every
    other frame gets a fresh one, because feeding an image back through the same noise again
    and again burns that noise into it. A seed the user set on this exact frame always wins.
    """
    if state.is_field_overridden(iter, 'seed'):
        return seed
    if force_new or seed in used_seeds.values():
        return default_seed()
    return seed


def _run_iteration(
    engine: WorkflowEngine,
    sm: SettingsManager,
    iter: int,
    total_iter: int,
    loop_img_path: str,
    log_file: IO[str],
    state: LoopState,
    image_store: ImageStore,
    used_seeds: dict[int, int],
    force_new_seed: bool = False,
    no_input_image: bool = False,
    always_save: bool = False,
) -> bool:
    """Compute one frame. Returns False if it was discarded because of a pause."""
    # Read this before the settings: any later pause may come with changes to them.
    pause_count = state.get_pause_count()
    loopsettings = state.get_pre_elaborated(iter)

    # First iteration with no input image: force full denoise (txt2img)
    if iter == 0 and no_input_image:
        loopsettings.denoise_amt = 1.0

    loopsettings.seed = _choose_seed(state, iter, loopsettings.seed, used_seeds, force_new_seed)
    engine.apply_defaults(loopsettings)

    auto_params = AutomaticTransformParams(
        n=iter, offset=loopsettings.offset,
        total_n=total_iter, wavefile=sm.get_wavefile()
    )
    image, loopsettings.transforms = load_image_with_transforms(
        image_path=loop_img_path,
        transforms=loopsettings.transforms,
        auto_params=auto_params
    )

    result_image = engine.compute_iteration(image, loopsettings)

    # Discard the result if the loop was paused at any point during the computation, even
    # if it has been resumed since: the settings may have changed in between.
    paused = state.get_status() == LoopStatus.PAUSED or state.get_pause_count() != pause_count
    if paused and not always_save:
        return False

    settings_json = save_frame(result_image, loopsettings, iter + 1, loop_img_path, image_store, log_file)
    used_seeds[iter] = loopsettings.seed
    sm.update_seed(iter, loopsettings.seed)
    state.set_latest_image_index(iter + 1)
    state.store_settings(iter, settings_json)
    return True


def _rewind(
    restart_from: int,
    engine: WorkflowEngine,
    total_iter: int,
    loop_img_path: str,
    log_file: IO[str],
    state: LoopState,
    image_store: ImageStore,
    used_seeds: dict[int, int],
    no_input_image: bool = False,
) -> int:
    """
    Rewind so that image `restart_from` (1-based) is the next to be generated: delete it and
    every later image, and make the image before it the working image. Returns the iteration
    to run next.
    """
    redo_iter = restart_from - 1

    # Put the starting image in place before deleting anything.
    prev_filename = get_loop_img_filename(restart_from - 1)
    if image_store.has_image(prev_filename):
        image_store.copy_image_to_path(prev_filename, loop_img_path)
    elif no_input_image and restart_from == 1:
        # txt2img mode: frame 0 was never saved, create a blank image
        engine.create_blank_image_for_model([loop_img_path])
    else:
        raise FileNotFoundError(f"Cannot restart: {prev_filename} not found in image store")

    image_store.delete_images([get_loop_img_filename(idx) for idx in range(restart_from, total_iter + 1)])
    state.clear_timestamps_from(redo_iter)
    state.clear_settings_from(redo_iter)
    for iter in [i for i in used_seeds if i >= redo_iter]:
        del used_seeds[iter]

    # Update these before regenerating so the UI knows the valid range
    state.set_latest_image_index(restart_from - 1)
    state.set_current_iteration(redo_iter)

    log_file.write(f"[RESTART from image {restart_from}]\n")
    log_file.flush()
    return redo_iter


def _wait_unless_commanded(state: LoopState, seconds: float):
    """Sleep, but return early if a stop, restart or pause comes in."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and not state.has_pending_command():
        time.sleep(COMMAND_POLL_SECS)


def interactive_looper_main(
    engine: WorkflowEngine,
    loop_img_path: str,
    output_folder: str,
    json_file: str,
    animation_file: str | None,
    animation_type: str,
    animation_params: dict[str, str],
    log_file: IO[str],
    state: LoopState,
    image_store: ImageStore = None,
    no_input_image: bool = False,
    start_iter: int = 0,
):
    sm = SettingsManager(json_file, animation_params)
    sm.validate()
    for warning in sm.get_warnings():
        print(f'Warning: {warning}')
    state.set_settings_manager(sm)
    state.init_pre_elaborated(sm, json_file, animation_params)

    try:
        engine.setup()
        total_iter = sm.get_total_iterations()
        iter = start_iter
        used_seeds: dict[int, int] = {}
        rerolling = False       # the next frame is the first one after a restart
        animated = False        # the finished animation has been written
        backoff = RECONNECT_BACKOFF_SECS

        # Commands are handled in one place, here at the top, so a stop, restart or pause
        # works the same whether the loop is running, retrying, paused or finished.
        while not state.is_stop_requested():
            restart_from = state.get_and_clear_restart_request()
            if restart_from is not None:
                try:
                    iter = _rewind(
                        restart_from=restart_from,
                        engine=engine,
                        total_iter=total_iter,
                        loop_img_path=loop_img_path,
                        log_file=log_file,
                        state=state,
                        image_store=image_store,
                        used_seeds=used_seeds,
                        no_input_image=no_input_image,
                    )
                except FileNotFoundError as e:
                    # Nothing has been deleted yet, so the run can carry on from where it was
                    state.set_warning(str(e))
                    state.pause()
                    continue
                rerolling, animated = True, False
                backoff = RECONNECT_BACKOFF_SECS

            if iter >= total_iter:
                state.set_status(LoopStatus.COMPLETED)
                if animation_file is not None and not animated:
                    _write_animation(image_store, output_folder, animation_file, animation_type, animation_params)
                animated = True
                time.sleep(COMMAND_POLL_SECS)
                continue

            if not state.mark_running():
                state.wait_if_paused()
                continue

            state.set_current_iteration(iter)
            state.mark_iteration_start()
            try:
                saved = _run_iteration(
                    engine=engine,
                    sm=sm,
                    iter=iter,
                    total_iter=total_iter,
                    loop_img_path=loop_img_path,
                    log_file=log_file,
                    state=state,
                    image_store=image_store,
                    used_seeds=used_seeds,
                    force_new_seed=rerolling,
                    no_input_image=no_input_image,
                    # Pausing right after a reroll still shows the rerolled frame
                    always_save=rerolling,
                )
            except Exception as e:
                if is_connection_error(e):
                    # ComfyUI is unreachable (e.g. laptop sleep). Keep trying until it is back.
                    msg = f"Connection lost, retrying in {backoff}s..."
                    logger.warning("Iteration %d: %s — %s", iter, msg, e)
                    state.set_warning(msg)
                    log_file.write(f"[WARNING] {msg} {e}\n")
                    log_file.flush()
                    _wait_unless_commanded(state, backoff)
                    backoff = min(backoff * 2, RECONNECT_MAX_BACKOFF_SECS)
                else:
                    # Trying again would fail the same way. Pause so the settings can be fixed.
                    msg = f"Image {iter + 1} failed: {e or type(e).__name__}"
                    logger.exception(msg)
                    state.set_warning(msg)
                    log_file.write(f"[ERROR] {msg}\n")
                    log_file.flush()
                    state.pause()
                continue

            state.set_warning(None)
            backoff = RECONNECT_BACKOFF_SECS
            if saved:
                state.mark_iteration_complete()
                rerolling = False
                iter += 1

        state.set_status(LoopStatus.STOPPED)

    except Exception as e:
        state.set_error(str(e))
        raise


def _write_animation(
    image_store: ImageStore,
    output_folder: str,
    animation_file: str,
    animation_type: str,
    animation_params: dict[str, str],
):
    anim_folder, needs_cleanup = image_store.get_paths_for_animation()
    try:
        make_animation(
            type=animation_type,
            input_folder=anim_folder,
            output_animation=os.path.join(output_folder, animation_file),
            params=animation_params
        )
    finally:
        if needs_cleanup:
            shutil.rmtree(anim_folder, ignore_errors=True)
