import time
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional

import numpy as np


@dataclass
class MeasurementResult:
    temperature: float
    spectrum: np.ndarray
    timestamps: List[float]
    raw_spectra: List[np.ndarray]


def average_spectrum(
    spectrum_callback: Callable[[], np.ndarray],
    acquisition_time_s: float,
    sample_interval_s: float = 0.5,
) -> MeasurementResult:
    """Acquire repeated spectra and return their average."""
    raw_spectra: List[np.ndarray] = []
    timestamps: List[float] = []
    start_time = time.perf_counter()
    while time.perf_counter() - start_time < acquisition_time_s:
        spectrum = spectrum_callback()
        raw_spectra.append(spectrum)
        timestamps.append(time.time())
        time.sleep(sample_interval_s)

    if not raw_spectra:
        raise RuntimeError("No spectrum data acquired during averaging period.")

    average = np.mean(np.vstack(raw_spectra), axis=0)
    return MeasurementResult(
        temperature=float("nan"),
        spectrum=average,
        timestamps=timestamps,
        raw_spectra=raw_spectra,
    )


def wait_for_thermalization(
    check_callback: Callable[[], bool],
    timeout_s: float = 1800,
    poll_interval_s: float = 5,
) -> bool:
    """Wait until the thermalization check callback returns True."""
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if check_callback():
            return True
        time.sleep(poll_interval_s)
    return False


def automated_noise_measurement(
    temperature_steps: Iterable[float],
    heater_off_callback: Callable[[], None],
    heater_set_callback: Callable[[float], None],
    spectrum_callback: Callable[[], np.ndarray],
    thermalization_check_callback: Callable[[], bool],
    acquisition_time_s: float,
    sample_interval_s: float = 0.5,
    initial_settle_s: float = 10.0,
    thermal_timeout_s: float = 1800,
    thermal_poll_interval_s: float = 5.0,
) -> List[MeasurementResult]:
    """Run an automated noise measurement sequence over multiple temperature steps."""
    results: List[MeasurementResult] = []

    # Start with heater off and an initial measurement
    heater_off_callback()
    print("Heater off: starting initial measurement...")
    initial_result = average_spectrum(
        spectrum_callback,
        acquisition_time_s=acquisition_time_s,
        sample_interval_s=sample_interval_s,
    )
    initial_result.temperature = 0.0
    results.append(initial_result)

    for temperature in temperature_steps:
        print(f"Setting heater to {temperature} K and waiting for thermalization...")
        heater_set_callback(temperature)
        thermalized = wait_for_thermalization(
            check_callback=thermalization_check_callback,
            timeout_s=thermal_timeout_s,
            poll_interval_s=thermal_poll_interval_s,
        )
        if not thermalized:
            raise TimeoutError(
                f"Thermalization did not complete within {thermal_timeout_s} seconds for temperature {temperature}."
            )

        time.sleep(initial_settle_s)
        print(f"Thermalized at {temperature}, acquiring spectrum...")
        measurement = average_spectrum(
            spectrum_callback,
            acquisition_time_s=acquisition_time_s,
            sample_interval_s=sample_interval_s,
        )
        measurement.temperature = temperature
        results.append(measurement)

    return results


# Example hardware interface wrappers ------------------------------------------------

def example_heater_off() -> None:
    """Switch the heater off. Replace this with your actual instrument command."""
    print("[DEBUG] Heater off command sent")


def example_heater_set(temperature: float) -> None:
    """Set the heater temperature. Replace with actual instrument control."""
    print(f"[DEBUG] Heater set to {temperature}")


def example_spectrum_acquisition() -> np.ndarray:
    """Acquire a single spectrum from the analyzer. Replace with your SA API."""
    freqs = np.linspace(1e9, 10e9, 201)
    noise = np.random.normal(loc=-120.0, scale=0.5, size=freqs.shape)
    return noise


def example_thermalization_check() -> bool:
    """Return True when the system has thermalized. Replace with a real check."""
    return True


def main() -> None:
    temperature_steps = [0.007, 0.008, 0.009, 0.010, 0.011]  # Replace with your target temperatures
    acquisition_time_s = 10 * 60.0
    sample_interval_s = 5.0

    results = automated_noise_measurement(
        temperature_steps=temperature_steps,
        heater_off_callback=example_heater_off,
        heater_set_callback=example_heater_set,
        spectrum_callback=example_spectrum_acquisition,
        thermalization_check_callback=example_thermalization_check,
        acquisition_time_s=acquisition_time_s,
        sample_interval_s=sample_interval_s,
        initial_settle_s=15.0,
        thermal_timeout_s=1200.0,
        thermal_poll_interval_s=10.0,
    )

    print("Measurement complete. Results summary:")
    for result in results:
        print(f"Temperature: {result.temperature}, samples: {len(result.raw_spectra)}")


if __name__ == "__main__":
    main()

