import os
import tqdm
from typing import IO, Any
from dataclasses import fields
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from image_processing.animator import make_animation
from utils.json_spec import SettingsManager, default_seed, LoopSettings
from image_processing.transforms import load_image_with_transforms, AutomaticTransformParams
from utils.image_store import ImageStore
from utils.util import get_loop_img_filename

class WorkflowEngine:
    """
    Base class that can be overridden for different models
    """
    
    NAME = None
    DEFAULT_SETTING_DICT = {}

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
    pnginfo.add_text(key='looper_settings', value=settings_json, zip=False)

    os.makedirs(os.path.dirname(loop_img_path) or '.', exist_ok=True)
    image.save(loop_img_path, pnginfo=pnginfo, compress_level=0)

    filename = get_loop_img_filename(image_index)
    image_store.write_image(filename, image, png_info=pnginfo)

    log_file.write(f"{filename}:\n{settings_json}\n\n")
    log_file.flush()
    return settings_json

def looper_main(
    engine: WorkflowEngine,
    loop_img_path: str,
    output_folder: str,
    json_file: str,
    animation_file: str | None,
    animation_type: str,
    animation_params: dict[str, str],
    log_file: IO[str],
    no_input_image: bool = False,
    image_store: ImageStore = None,
):
    sm = SettingsManager(json_file, animation_params)
    sm.validate()
    for warning in sm.get_warnings():
        print(f'Warning: {warning}')

    engine.setup()
    prev_seed = None
    total_iter = sm.get_total_iterations()
    for iter in tqdm.tqdm(range(total_iter)):
        print()

        # load settings from JSON
        loopsettings = sm.get_elaborated_loopsettings_for_iter(iter)
        if iter == 0 and no_input_image:
            loopsettings.denoise_amt = 1.0
        transforms = loopsettings.transforms
        seed = loopsettings.seed

        # if a new seed is explicitly set, use it, otherwise always get a new one
        if seed == prev_seed:
            seed = default_seed()
            loopsettings.seed = seed
        sm.update_seed(iter, seed)
        prev_seed = seed

        engine.apply_defaults(loopsettings)

        # load in image & apply transforms
        auto_params = AutomaticTransformParams(n=iter, offset=loopsettings.offset, total_n=total_iter, wavefile=sm.get_wavefile())
        image, loopsettings.transforms = load_image_with_transforms(
            image_path=loop_img_path,
            transforms=transforms,
            auto_params=auto_params
        )

        # generate the image in a workflow specific manner
        result_image = engine.compute_iteration(image, loopsettings)

        save_frame(result_image, loopsettings, iter + 1, loop_img_path, image_store, log_file)

    # save animation
    if animation_file is not None:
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
                import shutil
                shutil.rmtree(anim_folder, ignore_errors=True)
