import os
import logging
import re
import threading
from typing import Optional

from image_processing.morph import check_morph
from interactive.loop_state import LoopState
from workflow.engine_factory import create_workflow
from workflow.looper_workflow import looper_main, open_log, open_run
from supervisor.rehearsal import Rehearsal, shorten
from supervisor.judge import Judge, JudgeConfig
from supervisor.supervisor import Options, Supervisor
from utils.json_spec import SettingsManager
from utils.comfyui_client import ComfyUIClient
from utils.image_store import ImageStore, FilesystemImageStore, ZipImageStore
from utils.util import LOOP_IMG, PROJECT_ROOT, get_default_output_folder, get_loop_img_filename

logger = logging.getLogger(__name__)


def create_supervisor(config: Optional[JudgeConfig], comfyui: ComfyUIClient, workflow_type: str,
                      loop_state: LoopState, image_store: ImageStore, rehearsal_of: Optional[str] = None) -> Optional[Supervisor]:
    """A supervisor that is still off, or None if there is no judge. In a rehearsal, one that tunes the workflow."""
    if config is None:
        return None
    # The trimmed Muse and SDXL fit on a 24 GB card together. SD3.5 and Flux need all of it.
    judge = Judge(config, comfyui, share=workflow_type == 'sdxl')
    return Rehearsal(loop_state, image_store, judge, rehearsal_of) if rehearsal_of else Supervisor(loop_state, image_store, judge)


class AppState:
    """Manages the lifecycle of loop sessions. Flask gets a reference to this."""

    def __init__(
        self,
        workflow_type: str,
        comfyui_url: str,
        input_img: Optional[str],
        animation_type: str,
        animation_filename: Optional[str],
        animation_params: dict,
        use_zip: bool = False,
        judge_config: Optional[JudgeConfig] = None,
    ):
        self._workflow_type = workflow_type
        self._input_img = input_img
        self._animation_type = animation_type
        self._animation_filename = animation_filename
        self._animation_params = animation_params
        self._client = ComfyUIClient(comfyui_url)
        self._use_zip = use_zip
        self._judge_config = judge_config

        self._lock = threading.Lock()
        self._loop_state: Optional[LoopState] = None
        self._loop_thread: Optional[threading.Thread] = None
        self._current_json_file: Optional[str] = None
        self._current_output_folder: Optional[str] = None
        self._image_store: Optional[ImageStore] = None
        self._supervisor: Optional[Supervisor] = None

    def get_judge_name(self) -> Optional[str]:
        """Who can supervise runs here, if anyone."""
        return self._judge_config.name if self._judge_config else None

    def start_loop(self, json_file: str, output_folder: Optional[str] = None, input_img: Optional[str] = None,
                   supervise: Optional[dict] = None, morph: Optional[int] = None, rehearse: bool = False) -> dict:
        """Start a new loop session. Raises if a loop is already running.

        supervise starts the supervisor too, with these options ({} for the defaults).
        morph is the number of images over which a scene turns into the next, if not the workflow's own.
        rehearse plays every scene in short, for the supervisor to tune. It writes a new workflow.

        input_img overrides the CLI-provided input image:
          - None  → use CLI default (self._input_img)
          - ""    → force txt2img (no starting image)
          - path  → use that image
        """
        with self._lock:
            if self._loop_state is not None and self._loop_thread is not None and self._loop_thread.is_alive():
                raise RuntimeError("A loop is already running. Stop it first.")

            if output_folder is None:
                output_folder = get_default_output_folder(json_file) + ('_rehearsal' if rehearse else '')

            output_folder = os.path.abspath(output_folder)

            # Determine effective input image
            if input_img is not None:
                effective_input_img = input_img if input_img != "" else None
            else:
                effective_input_img = self._input_img

            if rehearse and supervise is None:
                supervise = {}
            if supervise is not None:
                if self._judge_config is None:
                    raise ValueError("Nobody is set up to supervise. See supervisor.example.json.")
                Options(**supervise)    # complain about bad options before anything is created

            if morph is not None:
                check_morph(morph)

            rehearsal_of = None
            if rehearse:
                rehearsal_of, json_file = json_file, shorten(json_file, output_folder, morph)

            engine = create_workflow(self._workflow_type, self._client)
            loop_state, self._image_store = open_run(
                engine, json_file, output_folder, effective_input_img, self._animation_params, self._use_zip, morph=morph)
            supervisor = create_supervisor(
                self._judge_config, self._client, self._workflow_type, loop_state, self._image_store, rehearsal_of)
            if supervise is not None:
                supervisor.start(supervisor.with_defaults(supervise), by='person')
            self._launch(engine, json_file, output_folder, loop_state, self._image_store, supervisor)

            return {
                'json_file': json_file,
                'output_folder': output_folder,
                'total_iterations': loop_state.get_total_iterations(),
            }

    def _launch(self, engine, json_file: str, output_folder: str, loop_state: LoopState,
                image_store: ImageStore, supervisor: Optional[Supervisor], start_iter: int = 0):
        """Open the log and run the loop on a background thread. Call with the lock held."""
        log_file = open_log(output_folder)
        if start_iter > 0:
            log_file.write(f"\n[RESUMED from image {start_iter}]\n")
            log_file.flush()

        def run_loop():
            try:
                looper_main(
                    engine=engine,
                    loop_img_path=LOOP_IMG,
                    animation_file=self._animation_filename,
                    animation_type=self._animation_type,
                    log_file=log_file,
                    state=loop_state,
                    image_store=image_store,
                    start_iter=start_iter,
                    supervisor=supervisor,
                )
            except Exception as e:
                logger.error("Loop thread error: %s", e, exc_info=True)
            finally:
                log_file.close()

        self._loop_state = loop_state
        self._supervisor = supervisor
        self._current_json_file = json_file
        self._current_output_folder = output_folder
        self._loop_thread = threading.Thread(target=run_loop, daemon=True)
        self._loop_thread.start()

    def resume_loop(self, folder_name: str) -> dict:
        """Resume a previous loop session from an output folder. Starts paused."""
        with self._lock:
            if self._loop_state is not None and self._loop_thread is not None and self._loop_thread.is_alive():
                raise RuntimeError("A loop is already running. Stop it first.")

            output_folder = str(PROJECT_ROOT / 'output' / folder_name)
            if not os.path.isdir(output_folder):
                raise FileNotFoundError(f"Output folder not found: {folder_name}")

            # Find the workflow JSON in the output folder
            json_files = [f for f in os.listdir(output_folder)
                          if f.endswith('.json') and not f.startswith('.')]
            if not json_files:
                raise FileNotFoundError(f"No workflow JSON found in {folder_name}")
            json_file = os.path.join(output_folder, json_files[0])

            # Detect image store type
            zip_path = os.path.join(output_folder, 'images.zip')
            if os.path.exists(zip_path):
                image_store = ZipImageStore(output_folder)
            else:
                image_store = FilesystemImageStore(output_folder)
            self._image_store = image_store

            # Determine latest_image_index from stored images
            images = image_store.list_images()
            loop_images = sorted([img for img in images if re.match(r'loop_img_\d+\.png$', img)])
            if not loop_images:
                raise FileNotFoundError(f"No images found in {folder_name}")

            # Parse highest image index
            last_img = loop_images[-1]
            latest_image_index = int(re.search(r'(\d+)', last_img).group(1))

            # Determine no_input_image: if loop_img_000000.png exists, we had an input image
            no_input_image = not image_store.has_image(get_loop_img_filename(0))

            # Copy latest image to LOOP_IMG (working image for next iteration)
            engine = create_workflow(self._workflow_type, self._client)
            if latest_image_index > 0:
                image_store.copy_image_to_path(get_loop_img_filename(latest_image_index), LOOP_IMG)
            elif not no_input_image:
                image_store.copy_image_to_path(get_loop_img_filename(0), LOOP_IMG)
            else:
                engine.create_blank_image_for_model([LOOP_IMG])

            # Validate settings from the output folder JSON
            sm = SettingsManager(json_file, self._animation_params)
            sm.validate()
            total_iterations = sm.get_total_iterations()

            # start_iter = latest_image_index (image N is produced by iteration N-1,
            # so the next iteration to run is latest_image_index)
            start_iter = latest_image_index

            loop_state = LoopState(
                total_iterations=total_iterations,
                output_folder=output_folder,
                no_input_image=no_input_image,
            )
            loop_state.pause()  # Start paused so user can inspect/adjust
            loop_state.set_latest_image_index(latest_image_index)
            loop_state.set_current_iteration(start_iter)

            loop_state.init_pre_elaborated(sm, json_file)
            loop_state.events.add('reopen', image=start_iter + 1)

            supervisor = create_supervisor(
                self._judge_config, self._client, self._workflow_type, loop_state, image_store)
            if supervisor is not None:
                supervisor.continue_from_log()
            self._launch(engine, json_file, output_folder, loop_state, image_store, supervisor, start_iter=start_iter)

            return {
                'json_file': json_file,
                'output_folder': output_folder,
                'total_iterations': total_iterations,
                'latest_image_index': latest_image_index,
            }

    def stop_loop(self):
        """Stop the current loop session. No-op if no loop is running."""
        with self._lock:
            if self._loop_state is None:
                return

            loop_state = self._loop_state
            loop_thread = self._loop_thread

        # Signal stop and unblock if paused (outside lock to avoid deadlock)
        loop_state.request_stop()
        loop_state.resume()

        if loop_thread is not None:
            loop_thread.join(timeout=15)

        with self._lock:
            if self._image_store is not None:
                try:
                    self._image_store.close()
                except Exception:
                    pass
            self._loop_state = None
            self._loop_thread = None
            self._current_json_file = None
            self._current_output_folder = None
            self._image_store = None
            self._supervisor = None

    def is_loop_running(self) -> bool:
        with self._lock:
            return (
                self._loop_state is not None
                and self._loop_thread is not None
                and self._loop_thread.is_alive()
            )

    def get_loop_state(self) -> Optional[LoopState]:
        with self._lock:
            return self._loop_state

    def get_supervisor(self) -> Optional[Supervisor]:
        with self._lock:
            return self._supervisor

    def get_current_json_file(self) -> Optional[str]:
        with self._lock:
            return self._current_json_file

    def get_current_json_name(self) -> Optional[str]:
        with self._lock:
            if self._current_json_file is None:
                return None
            return os.path.basename(self._current_json_file)

    def get_current_output_folder(self) -> Optional[str]:
        with self._lock:
            return self._current_output_folder

    def get_image_store(self) -> Optional[ImageStore]:
        with self._lock:
            return self._image_store
