"""Generate a reproducible MUSIC DOA spectrum figure."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from music import music_spectrum

def main():
    rng = np.random.default_rng(7)
    n_sensors, n_snapshots = 6, 1000
    true_angles = np.array([-30.0, 10.0, 50.0])
    scan_angles = np.arange(-90.0, 90.0001, 0.1)
    spacing = 0.5
    sensor_index = np.arange(n_sensors)[:, None]
    steering = np.exp(-2j*np.pi*spacing*sensor_index*np.sin(np.deg2rad(true_angles))[None, :])
    sources = (rng.standard_normal((true_angles.size,n_snapshots)) + 1j*rng.standard_normal((true_angles.size,n_snapshots)))/np.sqrt(2)
    clean = steering @ sources
    signal_power = np.mean(np.abs(clean)**2)
    noise_power = signal_power*10**(-15/10)
    noise = np.sqrt(noise_power/2)*(rng.standard_normal(clean.shape)+1j*rng.standard_normal(clean.shape))
    spectrum_db, eigenvalues = music_spectrum(clean+noise,true_angles.size,scan_angles,spacing)
    fig, ax = plt.subplots(figsize=(10,5.5), constrained_layout=True)
    ax.plot(scan_angles,spectrum_db,color="#1457a6",linewidth=1.8,label="MUSIC pseudospectrum")
    for i, angle in enumerate(true_angles):
        ax.axvline(angle,color="#c43c39",linestyle="--",linewidth=1.1,label="True source DOA" if i == 0 else None)
    ax.set(xlim=(-90,90),ylim=(-50,2),xlabel="Direction of arrival (degrees)",ylabel="Normalized MUSIC pseudospectrum (dB)",title="MUSIC DOA Estimation — Six-Element ULA")
    ax.grid(True,alpha=0.3); ax.legend(loc="lower center",ncol=2,frameon=True)
    output=Path(__file__).resolve().parents[1]/"assets"/"music_spectrum.png"
    output.parent.mkdir(parents=True,exist_ok=True); fig.savefig(output,dpi=180)
    print(f"Saved {output}"); print("True DOAs (degrees):",true_angles.tolist()); print("Covariance eigenvalues (descending):",np.round(eigenvalues,4))

if __name__ == "__main__":
    main()
