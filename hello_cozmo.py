import math
import time

import pycozmo
from pycozmo import lights


def main() -> None:
    with pycozmo.connect() as cli:
        cli.set_all_backpack_lights(lights.blue_light)
        cli.set_head_angle(math.radians(20.0), duration=1.0)
        cli.set_lift_height(40.0, duration=1.0)
        time.sleep(1.0)

        cli.drive_wheels(40.0, 40.0, duration=1.0)
        cli.drive_wheels(-40.0, -40.0, duration=1.0)

        cli.set_lift_height(0.0, duration=1.0)
        cli.set_head_angle(0.0, duration=1.0)
        cli.set_backpack_lights_off()


if __name__ == "__main__":
    main()
