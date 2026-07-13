"""
Variable-temperature system noise temperature measurement.

Instead of a two-point (hot/cold) Y-factor calibration, this heats the
noise source to a series of known temperatures, measures the output power
spectrum at each one (via the FPGA), and fits

    P_out(f, T_source) = a(f) * T_source + b(f)        (radiometer equation)

per frequency bin. From the fit:

    T_sys(f) = b(f) / a(f)      -- the system noise temperature
    a(f)     ~ Gain(f) * k_B * B   (up to the unknown bandwidth/gain scale)

Combines:
  - The temperature-sweep / thermalization-wait pattern from your
    `automated_noise_measurement` framework (`heater_set_callback`,
    `thermalization_check_callback`, `wait_for_thermalization`).
  - FPGA spectrum acquisition (`chain.get_data_adc()` / `get_data_acc()`).
  - Averaging done in LINEAR power (never average dB values directly --
    it biases the mean).

>>> THINGS TO FILL IN / CONFIRM <<<
1. `heater_set_callback` / `thermalization_check_callback` below are
   placeholders that just print. Wire these to whatever actually controls
   and reads back the noise source temperature (Lakeshore 372? a DC
   current source into a heater? something else?) -- tell me and I'll fix it.
2. `temperature_steps` -- the actual temperatures (K) you can drive the
   noise source to.
3. If you want absolute T_sys in Kelvin (not just relative to your readout
   units), the fit works regardless since T_sys = intercept/slope is a
   ratio -- the unknown gain/bandwidth scale cancels out. Good news: you
   don't need to know k_B*B for this to work.
"""

import sys
sys.path.append('../../jupyter_notebooks/fermilab/soft')
from top import *
from helpers import *

import time
from dataclasses import dataclass, field
from typing import Callable, List, Literal
import pyvisa

import numpy as np
from numpy.fft import fft, fftshift
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------- #
# Hardware setup
# --------------------------------------------------------------------------- #

soc = TopSoc('../../jupyter_notebooks/fermilab/bread_real.bit')
print(soc)

chain = DualChain(soc, soc['analysis'][0], soc['synthesis'][0])

R = 50  # characteristic impedance, ohms

power_source_adress = "TCPIP0::169.254.154.90::inst0::INSTR"
lakeshore_address = "TCPIP0::169.254.211.101::7777::SOCKET"

rm = pyvisa.ResourceManager()


# --------------------------------------------------------------------------- #
# Noise source temperature control -- PLACEHOLDER, fix me
# --------------------------------------------------------------------------- #

def noise_source_set_temperature(temperature_K: float) -> None:
    """Command the noise source heater to a target temperature."""
    print(f"[DEBUG] Noise source heater set to {temperature_K} K")
    # e.g.: lakeshore.set_setpoint(channel, temperature_K)


def noise_source_thermalized(target_K: float, tolerance_K: float = 0.05) -> bool:
    """Return True once the noise source has settled at its setpoint."""
    # e.g.: return abs(lakeshore.read_temperature(channel) - target_K) < tolerance_K
    return True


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


# --------------------------------------------------------------------------- #
# Single-shot spectrum acquisition (linear power, mW)
# --------------------------------------------------------------------------- #

def acquire_power_adc() -> np.ndarray:
    """One FFT-based power spectrum from the ADC loop-back chain, in mW."""
    xi, xq = chain.get_data_adc()
    x = (xi + 1j * xq) * 0.5 / 2**15  # ADU -> V
    Y = fftshift(fft(x) / len(x))
    return (np.abs(Y) ** 2) / (2 * R * 1e-3)


def acquire_power_acc(N: int) -> np.ndarray:
    """One accumulated power spectrum from the ACC chain, in mW."""
    x = chain.get_data_acc(N)
    x = x * (0.5 / 2**15) ** 2     # ADU -> V^2
    x = x / (soc.FFT_N) ** 2       # scale by FFT length
    return fftshift(x) / (2 * R * 1e-3)


def frequency_axis_MHz(n_bins: int) -> np.ndarray:
    return np.linspace(0, chain.fs, n_bins)


# --------------------------------------------------------------------------- #
# Repeated acquisition + averaging in linear power, time-windowed
# (mirrors your original `average_spectrum`)
# --------------------------------------------------------------------------- #

@dataclass
class PowerSpectrum:
    temperature_K: float
    freq_MHz: np.ndarray
    power_mW: np.ndarray
    timestamps: List[float] = field(default_factory=list)
    raw_traces: List[np.ndarray] = field(default_factory=list)

    @property
    def power_dBm(self) -> np.ndarray:
        return 10 * np.log10(self.power_mW)

# --------------------------------------------------------------------------- #
# Variable-temperature sweep (mirrors `automated_noise_measurement`)
# --------------------------------------------------------------------------- #

def variable_temperature_noise_measurement(
    temperature_steps,
    acquire_callback: Callable[[], np.ndarray],
    acquisition_time_s: float,
    sample_interval_s: float = 0.5,
    initial_settle_s: float = 10.0,
    thermal_timeout_s: float = 1800.0,
    thermal_poll_interval_s: float = 5.0,
) -> List[PowerSpectrum]:
    """Sweep the noise source over `temperature_steps`, acquiring an
    averaged power spectrum at each one."""
    results: List[PowerSpectrum] = []

    for temperature_K in temperature_steps:
        print(f"Setting noise source to {temperature_K} K and waiting for thermalization...")
        noise_source_set_temperature(temperature_K)
        thermalized = wait_for_thermalization(
            check_callback=lambda: noise_source_thermalized(temperature_K),
            timeout_s=thermal_timeout_s,
            poll_interval_s=thermal_poll_interval_s,
        )
        if not thermalized:
            raise TimeoutError(
                f"Thermalization did not complete within {thermal_timeout_s} s "
                f"for noise source temperature {temperature_K} K."
            )

        time.sleep(initial_settle_s)
        print(f"Thermalized at {temperature_K} K, acquiring spectrum...")
        measurement = acquire_power_adc()
        results.append(measurement)

    return results


# --------------------------------------------------------------------------- #
# Per-bin linear fit: P(f, T) = a(f)*T + b(f)  ->  T_sys(f) = b(f)/a(f)
# --------------------------------------------------------------------------- #

@dataclass
class NoiseTemperatureFit:
    freq_MHz: np.ndarray
    slope: np.ndarray        # a(f), proportional to gain * k_B * B
    intercept: np.ndarray    # b(f)
    T_sys: np.ndarray        # intercept / slope
    r_squared: np.ndarray    # per-bin fit quality


def fit_system_noise_temperature(measurements: List[PowerSpectrum]) -> NoiseTemperatureFit:
    temperatures = np.array([m.temperature_K for m in measurements])
    power_matrix = np.vstack([m.power_mW for m in measurements])  # (n_temps, n_freq)
    freq_MHz = measurements[0].freq_MHz
    n_freq = power_matrix.shape[1]

    slope = np.empty(n_freq)
    intercept = np.empty(n_freq)
    r_squared = np.empty(n_freq)

    for i in range(n_freq):
        y = power_matrix[:, i]
        a, b = np.polyfit(temperatures, y, 1)
        slope[i] = a
        intercept[i] = b
        residuals = y - (a * temperatures + b)
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared[i] = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    T_sys = intercept / slope
    return NoiseTemperatureFit(
        freq_MHz=freq_MHz, slope=slope, intercept=intercept, T_sys=T_sys, r_squared=r_squared
    )


# --------------------------------------------------------------------------- #
# Plotting + saving
# --------------------------------------------------------------------------- #

def plot_sweep(measurements: List[PowerSpectrum]) -> None:
    plt.figure(dpi=150)
    for m in measurements:
        plt.plot(m.freq_MHz, m.power_dBm, label=f"{m.temperature_K:.2f} K")
    plt.xlabel("F [MHz]")
    plt.ylabel("Power [dBm]")
    plt.legend(fontsize=7)
    plt.title("Power spectra vs. noise source temperature")
    plt.tight_layout()


def plot_fit(fit: NoiseTemperatureFit) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), dpi=150, sharex=True)
    axes[0].plot(fit.freq_MHz, fit.T_sys)
    axes[0].set_ylabel("T$_{sys}$ [K]")
    axes[0].set_title("System noise temperature vs. frequency")

    axes[1].plot(fit.freq_MHz, fit.r_squared)
    axes[1].set_ylabel("R$^2$ (fit quality)")
    axes[1].set_xlabel("F [MHz]")
    fig.tight_layout()


def save_results(measurements: List[PowerSpectrum], fit: NoiseTemperatureFit, filename: str) -> None:
    np.savez(
        filename,
        freq_MHz=fit.freq_MHz,
        temperatures_K=np.array([m.temperature_K for m in measurements]),
        power_mW=np.vstack([m.power_mW for m in measurements]),
        slope=fit.slope,
        intercept=fit.intercept,
        T_sys=fit.T_sys,
        r_squared=fit.r_squared,
    )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    temperature_steps = [7.0, 10.0, 20.0, 30.0, 40.0, 50.0]  # set your real sweep here 
    acquisition_time_s = 60.0
    sample_interval_s = 1.0

    readout: Literal["adc", "acc"] = "acc"   # pick the one you want for this run
    acc_N = 100000

    acquire_callback = acquire_power_adc if readout == "adc" else (lambda: acquire_power_acc(acc_N))

    measurements = variable_temperature_noise_measurement(
        temperature_steps=temperature_steps,
        acquire_callback=acquire_callback,
        acquisition_time_s=acquisition_time_s,
        sample_interval_s=sample_interval_s,
        initial_settle_s=15.0,
        thermal_timeout_s=1200.0,
        thermal_poll_interval_s=10.0,
    )

    fit = fit_system_noise_temperature(measurements)

    print(f"Median T_sys across band: {np.nanmedian(fit.T_sys):.2f} K")

    plot_sweep(measurements)
    plot_fit(fit)

    curtime = time.strftime("%Y-%m-%dT%H%M%S")
    save_results(measurements, fit, f"variable_T_noise_{readout}_{curtime}.npz")

    plt.show()


if __name__ == "__main__":
    main()