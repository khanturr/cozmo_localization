import time

import pycozmo


def battery_percentage(voltage: float) -> int:
    empty_voltage = 3.4
    full_voltage = 4.2
    fraction = (voltage - empty_voltage) / (full_voltage - empty_voltage)
    return round(max(0.0, min(1.0, fraction)) * 100)


with pycozmo.connect() as cli:
    time.sleep(1.0)
    percent = battery_percentage(cli.battery_voltage)
    print(f"Cozmo battery: {percent}% ({cli.battery_voltage:.2f} V)")
