import os
import sys
import signal
import logging
import argparse

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%H:%M:%S',
)

from interactive.app_state import AppState, create_supervisor
from supervisor.rehearsal import shorten
from supervisor.judge import JudgeConfig
from workflow.engine_factory import get_all_workflows, create_workflow
from workflow.looper_workflow import looper_main, open_log, open_run
from image_processing.morph import check_morph
from image_processing.transforms import get_transform_help_string
from utils.json_spec import SettingsManager
from utils.comfyui_client import ComfyUIClient
from utils.util import LOOP_IMG, get_default_output_folder, parse_params

# constants
WSGI_THREADS = 8

def get_output_folder(output_folder_arg: str, total_reps: int, current_rep: int) -> str:
    if total_reps > 1:
        return os.path.join(output_folder_arg, f"pass_{current_rep}")
    else:
        return output_folder_arg

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Loop hallucinate', formatter_class=argparse.RawDescriptionHelpFormatter, epilog=get_transform_help_string())
    parser.add_argument('-i', '--input_img', type=str, required=False, default=None)
    parser.add_argument('-o', '--output_folder', type=str, required=False, default=None, help='Output folder (default: output/<workflow_name>_<timestamp>)')
    parser.add_argument('-j', '--json_file', type=str, required=False, default=None)
    parser.add_argument('-w', '--workflow_type', default='sdxl', choices=list(get_all_workflows()))
    parser.add_argument('-p', '--passes', type=int, default=1)
    parser.add_argument('-l', '--log_elaborated_settings', required=False, type=str, help='Will log the elaborated settings values only')
    parser.add_argument('-t', '--animation_type', type=str, default='gif', choices=['gif', 'mp4'])
    parser.add_argument('-a', '--animation_filename', type=str, required=False)
    parser.add_argument('-x', '--animation_param', action='append', dest='animation_params')
    parser.add_argument('-I', '--interactive', action='store_true', default=False, help='Launch interactive web control interface')
    parser.add_argument('-P', '--port', type=int, default=5000, help='Port for interactive web UI (default: 5000)')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Address the web UI listens on. The UI has no login, so use 127.0.0.1 to keep other machines out (default: 0.0.0.0)')
    parser.add_argument('-c', '--comfyui-url', type=str, default='http://localhost:8188', help='URL of the ComfyUI server (default: http://localhost:8188)')
    parser.add_argument('-z', '--zip-storage', action='store_true', default=False, help='Store output images in a zip file instead of loose PNGs')
    parser.add_argument('--morph', type=int, metavar='IMAGES', help='Turn one scene into the next over this many images, instead of all at once. Scenes with a "morph" of their own keep it (default: what the workflow says)')
    group = parser.add_argument_group('supervision', 'Let a vision model watch the run and correct scenes that go wrong. Needs supervisor.json, see supervisor.example.json.')
    group.add_argument('--supervise', action='store_true', default=False, help='Turn it on for the run given with -j')
    group.add_argument('--rehearse', action='store_true', default=False, help='Before a long run: play every scene of -j in short, let the model tune each one, and save the result as a new workflow in data/user')
    group.add_argument('--every', type=int, help='Images between checks (default: 15 with SDXL, otherwise 25)')
    group.add_argument('--tries', type=int, help='Corrections to try before giving up on a scene (default: 3)')
    group.add_argument('--first-look', action=argparse.BooleanOptionalAction, default=None, help='Judge the picture each scene grows out of, and have it drawn again until it is right (default: on)')
    group.add_argument('--then', choices=['pause', 'continue'], help='After that: pause and wait for you (default with -I), or continue with the best attempt (always without -I)')
    args = parser.parse_args()

    args.supervise |= args.rehearse
    supervise = {name: getattr(args, name) for name in ('every', 'tries', 'then', 'first_look') if getattr(args, name) is not None}
    if supervise and not args.supervise:
        parser.error('--every, --tries, --then and --first-look need --supervise')
    if args.supervise and not args.json_file:
        parser.error('--supervise needs -j/--json_file. Without one, turn it on in the browser.')
    if args.supervise and not args.interactive:
        if args.then == 'pause':
            parser.error('--then pause needs -I/--interactive, or nobody could resume the run')
        supervise['then'] = 'continue'

    if args.morph is not None:
        if not args.json_file:
            parser.error('--morph needs -j/--json_file. Without one, set it in the browser.')
        try:
            check_morph(args.morph)
        except ValueError as e:
            parser.error(str(e))

    # In non-interactive mode, -j is required
    if not args.interactive and not args.json_file:
        parser.error('-j/--json_file is required in non-interactive mode')

    if args.output_folder is None and args.json_file is not None:
        args.output_folder = get_default_output_folder(args.json_file) + ('_rehearsal' if args.rehearse else '')
        print(f"No output folder specified, using: {args.output_folder}")

    animation_params = parse_params(args.animation_params)

    client = ComfyUIClient(args.comfyui_url)
    try:
        judge_config = JudgeConfig.load()
    except ValueError as e:     # also a file that is not JSON
        parser.error(f'supervisor.json: {e}')
    if args.supervise and judge_config is None:
        parser.error('--supervise needs supervisor.json. Copy supervisor.example.json and fill it in.')

    if args.log_elaborated_settings:
        sm = SettingsManager(args.json_file, animation_params)
        sm.validate()
        sm.log_elaborated_settings(args.log_elaborated_settings)
        exit(0)

    if args.interactive:
        from interactive.flask_app import create_app

        app_state = AppState(
            workflow_type=args.workflow_type,
            comfyui_url=args.comfyui_url,
            input_img=args.input_img,
            animation_type=args.animation_type,
            animation_filename=args.animation_filename,
            animation_params=animation_params,
            use_zip=args.zip_storage,
            judge_config=judge_config,
        )

        # If json_file provided on CLI, auto-start the loop
        if args.json_file:
            output_folder = args.output_folder or get_default_output_folder(args.json_file)
            app_state.start_loop(args.json_file, output_folder, supervise=supervise if args.supervise else None, morph=args.morph, rehearse=args.rehearse)

        print(f"Interactive mode: open http://localhost:{args.port} in your browser")

        app = create_app(app_state)

        from waitress import create_server
        server = create_server(app, host=args.host, port=args.port, threads=WSGI_THREADS)

        def shutdown_handler(signum, frame):
            print("\nShutting down...")
            try:
                app_state.stop_loop()
            except Exception:
                pass
            server.close()
            sys.exit(0)

        signal.signal(signal.SIGINT, shutdown_handler)
        signal.signal(signal.SIGTERM, shutdown_handler)

        server.run()
    else:
        for rep in range(args.passes):
            output_folder = os.path.abspath(get_output_folder(args.output_folder, args.passes, rep))

            engine = create_workflow(args.workflow_type, client)
            json_file = shorten(args.json_file, output_folder, args.morph) if args.rehearse else args.json_file
            state, image_store = open_run(
                engine, json_file, output_folder, args.input_img, animation_params, args.zip_storage, morph=args.morph)
            supervisor = None
            if args.supervise:
                supervisor = create_supervisor(
                    judge_config, client, args.workflow_type, state, image_store, args.json_file if args.rehearse else None)
                supervisor.start(supervisor.with_defaults(supervise), by='person')
            with open_log(output_folder) as log_file:
                looper_main(
                    engine=engine,
                    loop_img_path=LOOP_IMG,
                    animation_file=args.animation_filename,
                    animation_type=args.animation_type,
                    log_file=log_file,
                    state=state,
                    image_store=image_store,
                    unattended=True,
                    supervisor=supervisor,
                )
            image_store.close()
            if args.rehearse:
                print(f"Tuned workflow: {supervisor.result}" if supervisor.result else "The rehearsal has no result. See events.jsonl.")
