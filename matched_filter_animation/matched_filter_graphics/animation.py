import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.animation import FuncAnimation
from pathlib import Path

import scienceplots
plt.style.use(['science'])

### add rc params to axes tickes and labels
plt.rcParams.update({
    "font.size": 16,
    "axes.labelsize": 18,
    "axes.titlesize": 18,
    "axes.linewidth": 1.2,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "xtick.minor.size": 3,
    "ytick.minor.size": 3,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    "xtick.minor.width": 0.8,
    "ytick.minor.width": 0.8,
    "legend.fontsize": 14,
    # White on black for dark slides
    "figure.facecolor": "black",
    "axes.facecolor": "black",
    "savefig.facecolor": "black",
    "savefig.transparent": False,
    "text.color": "white",
    "axes.edgecolor": "white",
    "axes.labelcolor": "white",
    "axes.titlecolor": "white",
    "xtick.color": "white",
    "ytick.color": "white",
    "grid.color": "white",
    "lines.color": "white",
    "legend.edgecolor": "white",
    "legend.labelcolor": "white",
})

GW150914_PARAMETERS = dict(
    mass_1=35.6, mass_2=30.6,            # detector-frame-ish masses [Msun]
    a_1=0.0, a_2=0.0, tilt_1=0.0, tilt_2=0.0, phi_12=0.0, phi_jl=0.0,
    luminosity_distance=2000.0,           # [Mpc]
    theta_jn=2.7, psi=1.0, phase=0.0,
    ra=1.95, dec=-1.27,
    geocent_time=1126259462.4,
)


def get_interferoemter_data(parameters=None, detector="L1", duration=8.0,
                            sampling_frequency=4096.0, minimum_frequency=20.0,
                            post_trigger_duration=4.0, approximant="IMRPhenomD",
                            seed=150914):
    """
    Set up a bilby interferoemter, inject a GW150914 like signal and return the time series data with signal and noise. 
    Also return the injectd signal timeseries. 

    Noise is Gaussian, coloured by the detector's default (aLIGO design) PSD.

    Returns
    -------
    time : array, seconds relative to the merger (geocent_time)
    data : array, noise + signal strain
    signal : array, injected signal strain (detector response)
    ifo : the bilby Interferometer (PSD, frequency-domain data, ...)
    """
    import bilby

    parameters = dict(GW150914_PARAMETERS if parameters is None else parameters)
    trigger_time = parameters["geocent_time"]
    start_time = trigger_time + post_trigger_duration - duration

    waveform_generator = bilby.gw.WaveformGenerator(
        duration=duration, sampling_frequency=sampling_frequency, start_time=start_time,
        frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
        parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
        waveform_arguments=dict(waveform_approximant=approximant,
                                reference_frequency=minimum_frequency,
                                minimum_frequency=minimum_frequency),
    )

    bilby.core.utils.random.seed(seed)
    ifo = bilby.gw.detector.get_empty_interferometer(detector)
    ifo.minimum_frequency = minimum_frequency
    ifo.set_strain_data_from_power_spectral_density(
        sampling_frequency=sampling_frequency, duration=duration, start_time=start_time)
    ifo.inject_signal(waveform_generator=waveform_generator, parameters=parameters)

    # Injected signal projected onto the detector, back in the time domain.
    polarizations = waveform_generator.frequency_domain_strain(parameters)
    signal_fd = ifo.get_detector_response(polarizations, parameters)
    signal = bilby.core.utils.infft(signal_fd, sampling_frequency)

    time = ifo.time_array - trigger_time
    data = ifo.time_domain_strain
    return time, data, signal, ifo

def main():
    time, data, signal, _ = get_interferoemter_data()

    signal_clip = np.where((time>-1.5) & (time<0.2))
    fig, axes = plt.subplots(3, 1, figsize = (8, 4.5), sharex = True)
    ax = axes[-1]
    ax.plot(time, data, alpha = 0.4, color = 'white')
    ax.plot(time[signal_clip], signal[signal_clip], color = 'white')
    ax.set_ylim(-1e-21, 1e-21)
    ax.grid(alpha = 0.5)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Strain")
    

    ax = axes[1]
    # Template: the clipped signal, slid along the time axis. Its merger (t = 0)
    # sits at the current SNR evaluation time, so it overlaps the injection when
    # the SNR peaks.
    template_time = time[signal_clip]
    template = signal[signal_clip]
    (template_line,) = ax.plot(template_time, template, color = 'white')
    ax.set_ylim(-1e-21, 1e-21)
    ax.grid(alpha = 0.5)
    ax.set_ylabel("Strain")

    steps = 200
    matched_filter_snr = np.random.uniform(0, 4, steps)
    matched_filter_snr_steps = np.linspace(time[0], time[-1], steps)

    # Edit snr timeseries
    index_zero = np.argmin(abs(matched_filter_snr_steps))
    matched_filter_snr[index_zero] = 20

    ax = axes[0]
    (snr_line,) = ax.plot([], [], color = 'white', lw = 2)
    ax.set_ylim(0, 22)
    ax.grid(alpha = 0.5)
    ax.set_ylabel("SNR")
    ax.set_title("Matched filtering to detect signal from noise", fontsize = 22)

    # Shared x-axis: fix the limits so nothing rescales while lines move.
    axes[-1].set_xlim(time[0], time[-1])

    def update(i):
        snr_line.set_data(matched_filter_snr_steps[:i + 1], matched_filter_snr[:i + 1])
        template_line.set_xdata(template_time + matched_filter_snr_steps[i])
        return snr_line, template_line

    anim = FuncAnimation(fig, update, frames = steps, interval = 50, blit = True)

    background = dict(facecolor = "black")
    if animation.writers.is_available("ffmpeg"):
        writer = animation.FFMpegWriter(
            fps = 20, codec = "libx264", extra_args = ["-pix_fmt", "yuv420p"])
        anim.save("matched_filter.mp4", writer = writer, dpi = 150,
                  savefig_kwargs = background)
    else:
        anim.save("matched_filter.gif", writer = "pillow", fps = 20, dpi = 100,
                  savefig_kwargs = background)

    # Final frame as a static figure.
    update(steps - 1)
    fig.savefig("test_data.pdf")


if __name__=="__main__":
    main()