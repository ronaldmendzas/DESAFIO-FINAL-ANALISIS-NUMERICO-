import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUTPUT_DIR = r"C:\Users\HP\OneDrive\Desktop\TAREAS DE TODO DE LA LIC BRIGIDA\DESAFIO FINAL\output"

def main():
    with open(OUTPUT_DIR + "\\spline_data.json", "r") as f:
        data = json.load(f)

    t_fine = np.array(data["t_fine"])
    y_spline = np.array(data["y_spline"])

    y_spline_centered = y_spline - np.mean(y_spline)

    N = len(y_spline_centered)
    dt = t_fine[1] - t_fine[0]
    fs = 1.0 / dt

    fft_result = np.fft.fft(y_spline_centered)
    fft_freqs = np.fft.fftfreq(N, dt)

    magnitudes = np.abs(fft_result) / N
    phases = np.angle(fft_result)

    pos_mask = fft_freqs >= 0
    freqs_pos = fft_freqs[pos_mask]
    mags_pos = magnitudes[pos_mask] * 2

    fundamental_idx = np.argmax(mags_pos[1:]) + 1
    fundamental_freq = freqs_pos[fundamental_idx]
    fundamental_mag = mags_pos[fundamental_idx]
    fundamental_phase = phases[pos_mask][fundamental_idx]

    bio_freq_min = 8.0
    bio_freq_max = 15.0
    bio_freq_range = (bio_freq_min, bio_freq_max)
    bio_freq_mean = 12.0

    print("=== ANALISIS DE FOURIER - COLIBRI GIGANTE ===")
    print(f"\nParametros de muestreo:")
    print(f"  Puntos totales (N): {N}")
    print(f"  Intervalo de muestreo (dt): {dt:.6f} s")
    print(f"  Frecuencia de muestreo (fs): {fs:.1f} Hz")
    print(f"  Resolucion frecuencial: {freqs_pos[1] - freqs_pos[0]:.4f} Hz")

    print(f"\nResultado del analisis:")
    print(f"  Frecuencia fundamental detectada: {fundamental_freq:.2f} Hz")
    print(f"  Magnitud: {fundamental_mag:.4f}")
    print(f"  Fase: {np.degrees(fundamental_phase):.2f} grados")

    print(f"\nValidacion biologica (Colibri Gigante):")
    print(f"  Rango biologico: {bio_freq_min}-{bio_freq_max} Hz")
    print(f"  Frecuencia promedio biologica: {bio_freq_mean} Hz")
    print(f"  Frecuencia detectada: {fundamental_freq:.2f} Hz")

    if bio_freq_min <= fundamental_freq <= bio_freq_max:
        print(f"  VALIDACION: La frecuencia detectada esta dentro del rango biologico!")
    else:
        closest_bio = min([8, 10, 12, 15], key=lambda x: abs(x - fundamental_freq))
        print(f"  La frecuencia detectada esta fuera del rango biologico.")
        print(f"  Frecuencia biologica mas cercana: ~{closest_bio} Hz")

    harmonics = []
    for h in range(2, 8):
        h_freq = fundamental_freq * h
        if h_freq < fs / 2:
            h_idx = np.argmin(np.abs(freqs_pos - h_freq))
            if mags_pos[h_idx] > 0.01 * fundamental_mag:
                harmonics.append((h, freqs_pos[h_idx], mags_pos[h_idx]))

    print(f"\nArmonicos detectados:")
    for h, hf, hm in harmonics:
        print(f"  Armonico {h}: {hf:.2f} Hz (magnitud: {hm:.4f})")

    N_components = min(5, len(harmonics) + 1)
    t_reconstruct = np.linspace(t_fine[0], t_fine[-1], N)
    y_fourier = (fundamental_mag * np.cos(2 * np.pi * fundamental_freq * t_reconstruct + fundamental_phase))

    for h, hf, hm in harmonics[:4]:
        h_phase = phases[pos_mask][np.argmin(np.abs(freqs_pos - hf))]
        y_fourier += hm * np.cos(2 * np.pi * hf * t_reconstruct + h_phase)

    y_fourier += np.mean(y_spline)

    fourier_data = {
        "fundamental_freq": float(fundamental_freq),
        "fundamental_mag": float(fundamental_mag),
        "fundamental_phase_deg": float(np.degrees(fundamental_phase)),
        "bio_freq_range": [bio_freq_min, bio_freq_max],
        "bio_freq_mean": bio_freq_mean,
        "harmonics": [{"order": h, "freq": float(f), "mag": float(m)} for h, f, m in harmonics],
        "fs": float(fs),
        "N": int(N),
        "freqs_pos": freqs_pos.tolist(),
        "mags_pos": mags_pos.tolist(),
        "t_reconstruct": t_reconstruct.tolist(),
        "y_fourier": y_fourier.tolist(),
        "y_spline": y_spline.tolist(),
        "t_fine": t_fine.tolist()
    }

    with open(OUTPUT_DIR + "\\fourier_data.json", "w") as f:
        json.dump(fourier_data, f, indent=2)
    print(f"\nDatos de Fourier guardados en {OUTPUT_DIR}\\fourier_data.json")

    # GRAFICOS
    fig, axes = plt.subplots(3, 2, figsize=(16, 16))

    ax1 = axes[0, 0]
    ax1.plot(t_fine, y_spline_centered, 'b-', linewidth=0.8, label='Senal del Spline (centrada)')
    ax1.set_xlabel('Tiempo (s)')
    ax1.set_ylabel('Posicion Y centrada (px)')
    ax1.set_title('Senal temporal del aleteo (despues del Spline Cubico)')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2 = axes[0, 1]
    ax2.plot(freqs_pos, mags_pos, 'r-', linewidth=0.8)
    ax2.axvline(x=fundamental_freq, color='green', linestyle='--', linewidth=1.5,
                label=f'f0 = {fundamental_freq:.2f} Hz')
    ax2.axvspan(bio_freq_min, bio_freq_max, alpha=0.2, color='yellow',
                label=f'Rango biologico ({bio_freq_min}-{bio_freq_max} Hz)')
    ax2.set_xlim(0, min(100, fs / 2))
    ax2.set_xlabel('Frecuencia (Hz)')
    ax2.set_ylabel('Magnitud')
    ax2.set_title('Espectro de Fourier - Transformada Rapida (FFT)')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    ax3 = axes[1, 0]
    ax3.plot(freqs_pos, mags_pos, 'r-', linewidth=0.8)
    ax3.axvline(x=fundamental_freq, color='green', linestyle='--', linewidth=1.5,
                label=f'f0 = {fundamental_freq:.2f} Hz')
    ax3.axvspan(bio_freq_min, bio_freq_max, alpha=0.2, color='yellow',
                label=f'Rango biologico ({bio_freq_min}-{bio_freq_max} Hz)')
    ax3.set_xlim(0, min(50, fs / 2))
    ax3.set_xlabel('Frecuencia (Hz)')
    ax3.set_ylabel('Magnitud')
    ax3.set_title('Espectro de Fourier (Zoom en frecuencias bajas)')
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    ax4 = axes[1, 1]
    ax4.plot(t_fine, y_spline, 'b-', linewidth=1, alpha=0.7, label='Spline Cubico')
    ax4.plot(t_reconstruct, y_fourier, 'r--', linewidth=1, alpha=0.8,
             label=f'Reconstruccion Fourier ({N_components} componentes)')
    ax4.set_xlabel('Tiempo (s)')
    ax4.set_ylabel('Posicion Y (px)')
    ax4.set_title('Comparacion: Spline Cubico vs Reconstruccion de Fourier')
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)

    ax5 = axes[2, 0]
    residual = np.interp(t_fine, t_reconstruct, y_fourier) - y_spline
    ax5.plot(t_fine, residual, 'purple', linewidth=0.8)
    ax5.set_xlabel('Tiempo (s)')
    ax5.set_ylabel('Error (px)')
    ax5.set_title('Residual: Reconstruccion Fourier - Spline Original')
    ax5.grid(True, alpha=0.3)

    ax6 = axes[2, 1]
    bar_data = [('f0\n(det)', fundamental_freq, 'green'),
                ('Bio\n(min)', bio_freq_min, 'orange'),
                ('Bio\n(prom)', bio_freq_mean, 'orange'),
                ('Bio\n(max)', bio_freq_max, 'orange')]
    for label, val, color in bar_data:
        ax6.bar(label, val, color=color, alpha=0.7)
    ax6.set_ylabel('Frecuencia (Hz)')
    ax6.set_title('Validacion: Frecuencia detectada vs Rango Biologico')
    ax6.grid(True, alpha=0.3, axis='y')

    plt.suptitle('Analisis de Fourier - Biomecanica del Colibri Gigante (Patagona gigas)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR + "\\03_fourier_analysis.png", dpi=150, bbox_inches='tight')
    print("Graficos de Fourier guardados")
    plt.close()

    # Armónicos individuales
    fig, ax = plt.subplots(figsize=(14, 6))
    t_plot = np.linspace(0, 1, 1000)
    ax.plot(t_plot, np.sin(2 * np.pi * fundamental_freq * t_plot),
            label=f'f0 = {fundamental_freq:.2f} Hz')
    for h, hf, hm in harmonics[:3]:
        scale = hm / fundamental_mag
        ax.plot(t_plot, scale * np.sin(2 * np.pi * hf * t_plot), '--',
                label=f'A{h} = {hf:.2f} Hz (rel: {scale:.2f})')
    ax.set_xlabel('Tiempo (s)')
    ax.set_ylabel('Amplitud normalizada')
    ax.set_title('Componentes frecuenciales del aleteo')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.savefig(OUTPUT_DIR + "\\03_componentes_fourier.png", dpi=150, bbox_inches='tight')
    print("Grafico de componentes guardado")
    plt.close()

if __name__ == "__main__":
    main()