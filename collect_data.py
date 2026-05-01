import argparse
import csv
import json
import math
import random
import threading
import time
from datetime import datetime
from pathlib import Path

import pycozmo
import numpy as np
from PIL import Image
from pycozmo import event, lights


IMAGE_SIZE = (160, 120)


class CameraBuffer:
    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._latest: Image.Image | None = None
        self._count = 0

    def handle_frame(self, _cli, image: Image.Image) -> None:
        with self._condition:
            self._latest = image.copy()
            self._count += 1
            self._condition.notify_all()

    def wait_for_frame(self, timeout: float = 5.0) -> Image.Image:
        deadline = time.monotonic() + timeout
        with self._condition:
            start_count = self._count
            while self._count == start_count:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Timed out waiting for a camera frame from Cozmo.")
                self._condition.wait(remaining)
            assert self._latest is not None
            return self._latest.copy()


def save_observation(image: Image.Image, path: Path) -> None:
    image.convert("L").resize(IMAGE_SIZE).save(path)


def stripe_score(image: Image.Image) -> float:
    arr = np.asarray(image.convert("L").resize(IMAGE_SIZE), dtype=np.float32)
    vertical_diffs_by_column = np.abs(np.diff(arr, axis=0)).mean(axis=0)
    return float(np.percentile(vertical_diffs_by_column, 95))


def is_bad_frame(image: Image.Image, stripe_threshold: float) -> bool:
    arr = np.asarray(image.convert("L").resize(IMAGE_SIZE), dtype=np.float32)
    brightness = float(arr.mean() / 255.0)
    saturation = float(np.mean((arr <= 2) | (arr >= 253)))
    return (
        brightness > 0.90
        or brightness < 0.04
        or saturation > 0.40
        or stripe_score(image) > stripe_threshold
    )


def drive(cli, left_speed: float, right_speed: float, duration: float) -> None:
    cli.drive_wheels(left_speed, right_speed, duration=duration)


def execute_action(cli, action: dict) -> None:
    name = action["name"]
    if name == "forward":
        drive(cli, 35.0, 35.0, 0.75)
    elif name == "backward":
        drive(cli, -35.0, -35.0, 0.75)
    elif name == "turn_left":
        drive(cli, -25.0, 25.0, 0.55)
    elif name == "turn_right":
        drive(cli, 25.0, -25.0, 0.55)
    elif name == "push":
        drive(cli, 45.0, 45.0, 1.0)
    elif name == "noop":
        time.sleep(0.75)
    else:
        raise ValueError(f"Unknown action: {name}")


def reset_head(cli, angle_degrees: float) -> None:
    cli.set_head_angle(math.radians(angle_degrees), duration=0.5)
    time.sleep(0.6)


def action_library() -> list[dict]:
    return [
        {"name": "forward", "encoding": [1, 0, 0, 0, 0, 0]},
        {"name": "backward", "encoding": [0, 1, 0, 0, 0, 0]},
        {"name": "turn_left", "encoding": [0, 0, 1, 0, 0, 0]},
        {"name": "turn_right", "encoding": [0, 0, 0, 1, 0, 0]},
        {"name": "push", "encoding": [0, 0, 0, 0, 1, 0]},
        {"name": "noop", "encoding": [0, 0, 0, 0, 0, 1]},
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect action-conditioned Cozmo image transition data."
    )
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--actions",
        nargs="+",
        default=["forward", "turn_left", "turn_right", "noop"],
        choices=[action["name"] for action in action_library()],
    )
    parser.add_argument("--settle", type=float, default=0.6)
    parser.add_argument("--head-angle", type=float, default=0.0)
    parser.add_argument(
        "--pause-every",
        type=int,
        default=0,
        help="Pause every N trials so you can reset the robot/object. Use 0 to disable.",
    )
    parser.add_argument("--warmup-frames", type=int, default=6)
    parser.add_argument("--startup-wait", type=float, default=2.0)
    parser.add_argument("--max-frame-attempts", type=int, default=12)
    parser.add_argument("--stripe-threshold", type=float, default=35.0)
    parser.add_argument(
        "--color",
        action="store_true",
        help="Capture color frames. Grayscale is the default because it is more reliable with PyCozmo.",
    )
    return parser.parse_args()


def capture_clean_frame(
    camera: CameraBuffer,
    warmup_frames: int,
    max_attempts: int,
    stripe_threshold: float,
) -> Image.Image:
    image = camera.wait_for_frame()
    for _ in range(warmup_frames):
        image = camera.wait_for_frame()
    for attempt in range(max_attempts):
        if not is_bad_frame(image, stripe_threshold):
            return image
        print(f"Skipping suspicious camera frame (attempt {attempt + 1}/{max_attempts})")
        image = camera.wait_for_frame()
    return image


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    actions_by_name = {action["name"]: action for action in action_library()}
    allowed_actions = [actions_by_name[name] for name in args.actions]

    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = args.out / session_id
    image_dir = session_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = session_dir / "transitions.csv"
    config_path = session_dir / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "session_id": session_id,
                "image_size": IMAGE_SIZE,
                "color": args.color,
                "head_angle_degrees": args.head_angle,
                "pause_every": args.pause_every,
                "warmup_frames": args.warmup_frames,
                "startup_wait": args.startup_wait,
                "max_frame_attempts": args.max_frame_attempts,
                "stripe_threshold": args.stripe_threshold,
                "actions": allowed_actions,
                "trials": args.trials,
                "seed": args.seed,
            },
            indent=2,
        )
    )

    camera = CameraBuffer()

    with pycozmo.connect() as cli:
        cli.add_handler(event.EvtNewRawCameraImage, camera.handle_frame)
        cli.enable_camera(True, color=args.color)
        cli.set_all_backpack_lights(lights.green_light)
        reset_head(cli, args.head_angle)

        print("Waiting for camera stream...")
        time.sleep(args.startup_wait)
        capture_clean_frame(
            camera,
            args.warmup_frames,
            args.max_frame_attempts,
            args.stripe_threshold,
        )

        with metadata_path.open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "trial",
                    "action",
                    "action_encoding",
                    "before_image",
                    "after_image",
                    "timestamp",
                ],
            )
            writer.writeheader()

            for trial in range(args.trials):
                if args.pause_every > 0 and trial > 0 and trial % args.pause_every == 0:
                    cli.stop_all_motors()
                    cli.set_all_backpack_lights(lights.blue_light)
                    input(
                        f"Paused after {trial} trials. Reset Cozmo/block, then press Enter to continue..."
                    )
                    cli.set_all_backpack_lights(lights.green_light)
                    reset_head(cli, args.head_angle)

                action = rng.choice(allowed_actions)
                before_path = image_dir / f"{trial:04d}_before.png"
                after_path = image_dir / f"{trial:04d}_after.png"

                before = capture_clean_frame(
                    camera,
                    args.warmup_frames,
                    args.max_frame_attempts,
                    args.stripe_threshold,
                )
                save_observation(before, before_path)

                execute_action(cli, action)
                time.sleep(args.settle)

                after = capture_clean_frame(
                    camera,
                    args.warmup_frames,
                    args.max_frame_attempts,
                    args.stripe_threshold,
                )
                save_observation(after, after_path)

                writer.writerow(
                    {
                        "trial": trial,
                        "action": action["name"],
                        "action_encoding": json.dumps(action["encoding"]),
                        "before_image": str(before_path.relative_to(session_dir)),
                        "after_image": str(after_path.relative_to(session_dir)),
                        "timestamp": datetime.now().isoformat(timespec="seconds"),
                    }
                )
                f.flush()
                print(f"{trial + 1:03d}/{args.trials}: {action['name']}")

        cli.enable_camera(False)
        cli.set_backpack_lights_off()

    print(f"Saved dataset session to {session_dir}")


if __name__ == "__main__":
    main()
