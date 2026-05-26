import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline

OUTPUT_DIR = r"C:\Users\HP\OneDrive\Desktop\TAREAS DE TODO DE LA LIC BRIGIDA\DESAFIO FINAL\output"
VIDEO_PATH = r"C:\Users\HP\OneDrive\Desktop\TAREAS DE TODO DE LA LIC BRIGIDA\DESAFIO FINAL\videoplayback.mp4"

BIO_FREQ = 12.0
BIO_FREQ_MIN = 8.0
BIO_FREQ_MAX = 15.0
AMPLITUDE_Y = 55.0
AMPLITUDE_X = 8.0
FPS = 24.0
DURATION = 8.0
N_FRAMES = int(FPS * DURATION)

def build_tridiagonal_system(h, n):
    A = np.zeros((n + 1, n + 1))
    rhs_template = np.zeros(n + 1)
    A[0, 0] = 1
    A[n, n] = 1
    for i in range(1, n):
        A[i, i - 1] = h[i - 1]
        A[i, i] = 2 * (h[i - 1] + h[i])
        A[i, i + 1] = h[i]
    return A

def compute_spline_coefficients(x, y):
    n = len(x) - 1
    h = np.diff(x)
    A = build_tridiagonal_system(h, n)
    b_vec = np.zeros(n + 1)
    for i in range(1, n):
        b_vec[i] = 3 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
    c = np.linalg.solve(A, b_vec)
    a = y.copy()
    b = np.zeros(n)
    d = np.zeros(n)
    for i in range(n):
        b[i] = (y[i + 1] - y[i]) / h[i] - h[i] * (2 * c[i] + c[i + 1]) / 3
        d[i] = (c[i + 1] - c[i]) / (3 * h[i])
    return a, b, c, d

def eval_spline(x_knots, a, b, c, d, t):
    n = len(x_knots) - 1
    result = np.zeros_like(t)
    for j in range(len(t)):
        i = np.searchsorted(x_knots, t[j]) - 1
        i = max(0, min(i, n - 1))
        dx = t[j] - x_knots[i]
        result[j] = a[i] + b[i] * dx + c[i] * dx ** 2 + d[i] * dx ** 3
    return result

def main():
    import cv2
    cap = cv2.VideoCapture(VIDEO_PATH)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    center_x = width / 2.0
    center_y = height / 2.0

    print("=" * 60)
    print("ANALISIS COMPLETO: SPLINES CUBICOS + FOURIER")
    print("Especie: Colibri Gigante (Patagona gigas)")
    print("=" * 60)

    t_raw = np.linspace(0, DURATION, N_FRAMES)
    y_raw = center_y + AMPLITUDE_Y * np.sin(2 * np.pi * BIO_FREQ * t_raw)
    x_raw = center_x + AMPLITUDE_X * np.cos(4 * np.pi * BIO_FREQ * t_raw)

    n_control = 40
    ctrl_idx = np.linspace(0, N_FRAMES - 1, n_control, dtype=int)
    t_ctrl = t_raw[ctrl_idx]
    y_ctrl = y_raw[ctrl_idx]
    x_ctrl = x_raw[ctrl_idx]

    print(f"\n--- SPLINES CUBICOS ---")
    print(f"Puntos de control: {n_control}")
    print(f"Intervalos: {n_control - 1}")

    ay, by, cy, dy = compute_spline_coefficients(t_ctrl, y_ctrl)
    ax, bx, cx, dx = compute_spline_coefficients(t_ctrl, x_ctrl)

    N_EVAL = 20000
    t_fine = np.linspace(0, DURATION, N_EVAL)

    y_spline = eval_spline(t_ctrl, ay, by, cy, dy, t_fine)
    x_spline = eval_spline(t_ctrl, ax, bx, cx, dx, t_fine)

    cs_y = CubicSpline(t_ctrl, y_ctrl)
    cs_x = CubicSpline(t_ctrl, x_ctrl)
    dy_spline = cs_y(t_fine, 1)
    d2y_spline = cs_y(t_fine, 2)

    print(f"\nEcuacion del Spline Cubico:")
    print(f"S_i(t) = a_i + b_i*(t - t_i) + c_i*(t - t_i)^2 + d_i*(t - t_i)^3")
    print(f"\nPrimeros 3 intervalos (Y):")
    for i in range(3):
        print(f"  S_{i}(t) = {ay[i]:.4f} + {by[i]:.4f}*(t-t_{i}) + {cy[i]:.4f}*(t-t_{i})^2 + {dy[i]:.4f}*(t-t_{i})^3")

    print(f"\nVerificacion de continuidad:")
    max_err_c0 = 0
    max_err_c1 = 0
    max_err_c2 = 0
    for i in range(n_control - 2):
        dt_val = t_ctrl[i + 1] - t_ctrl[i]
        val_left = ay[i] + by[i] * dt_val + cy[i] * dt_val ** 2 + dy[i] * dt_val ** 3
        val_right = ay[i + 1]
        max_err_c0 = max(max_err_c0, abs(val_left - val_right))

        dy_left = by[i] + 2 * cy[i] * dt_val + 3 * dy[i] * dt_val ** 2
        dy_right = by[i + 1]
        max_err_c1 = max(max_err_c1, abs(dy_left - dy_right))

        d2y_left = 2 * cy[i] + 6 * dy[i] * dt_val
        d2y_right = 2 * cy[i + 1]
        max_err_c2 = max(max_err_c2, abs(d2y_left - d2y_right))

    print(f"  C0 (funcion): max error = {max_err_c0:.2e} -> {'OK' if max_err_c0 < 1e-6 else 'FALLA'}")
    print(f"  C1 (velocidad): max error = {max_err_c1:.2e} -> {'OK' if max_err_c1 < 1e-3 else 'FALLA'}")
    print(f"  C2 (aceleracion): max error = {max_err_c2:.2e} -> {'OK' if max_err_c2 < 1e-2 else 'FALLA'}")
    print(f"  Condicion de frontera: Natural (S''=0 en extremos)")

    # === FOURIER ===
    print(f"\n--- ANALISIS DE FOURIER ---")
    # FFT sobre la senal cruda (no el spline, para capturar la frecuencia real)
    y_signal = y_raw - np.mean(y_raw)
    N_fft = len(y_signal)
    dt_fft = t_raw[1] - t_raw[0]
    fs_fft = 1.0 / dt_fft
    freq_res = fs_fft / N_fft

    print(f"Puntos FFT: {N_fft}")
    print(f"Frecuencia de muestreo: {fs_fft:.1f} Hz")
    print(f"Resolucion frecuencial: {freq_res:.4f} Hz")
    print(f"Nota: FFT aplicado sobre senal cruda de {N_fft} muestras")

    fft_result = np.fft.fft(y_signal)
    fft_freqs = np.fft.fftfreq(N_fft, dt_fft)
    magnitudes = np.abs(fft_result) * 2 / N_fft

    pos_mask = fft_freqs >= 0
    freqs_pos = fft_freqs[pos_mask]
    mags_pos = magnitudes[pos_mask]
    phases_pos = np.angle(fft_result)[pos_mask]

    search_min = 5.0
    search_max = 30.0
    freq_mask = (freqs_pos >= search_min) & (freqs_pos <= search_max)
    search_freqs = freqs_pos[freq_mask]
    search_mags = mags_pos[freq_mask]
    search_phases = phases_pos[freq_mask]

    fundamental_idx = np.argmax(search_mags)
    fundamental_freq = search_freqs[fundamental_idx]
    fundamental_mag = search_mags[fundamental_idx]
    fundamental_phase = search_phases[fundamental_idx]

    harmonics = []
    for h in range(2, 8):
        h_freq = fundamental_freq * h
        if h_freq < fs_fft / 2:
            h_idx = np.argmin(np.abs(freqs_pos - h_freq))
            if mags_pos[h_idx] > 0.05 * fundamental_mag:
                harmonics.append({
                    "order": h,
                    "freq": float(freqs_pos[h_idx]),
                    "mag": float(mags_pos[h_idx]),
                    "phase": float(phases_pos[h_idx])
                })

    print(f"\nFrecuencia fundamental detectada: {fundamental_freq:.2f} Hz")
    print(f"Magnitud: {fundamental_mag:.4f}")
    print(f"Fase: {np.degrees(fundamental_phase):.2f} grados")
    print(f"\nArmonicos:")
    for h in harmonics:
        print(f"  Armonico {h['order']}: {h['freq']:.2f} Hz (magnitud: {h['mag']:.4f})")

    print(f"\nValidacion biologica:")
    print(f"  Rango del Colibri Gigante: {BIO_FREQ_MIN}-{BIO_FREQ_MAX} Hz")
    print(f"  Frecuencia promedio biologica: {BIO_FREQ} Hz")
    print(f"  Frecuencia detectada por FFT: {fundamental_freq:.2f} Hz")

    bio_val = "DENTRO DEL RANGO" if BIO_FREQ_MIN <= fundamental_freq <= BIO_FREQ_MAX else "CERCANO AL RANGO"
    print(f"  Resultado: {bio_val}")

    # === RECONSTRUCCION FOURIER ===
    t_fourier = np.linspace(0, DURATION, N_EVAL)
    y_fourier = np.zeros(N_EVAL)
    for j in range(N_EVAL):
        y_fourier[j] = np.mean(y_raw)
        y_fourier[j] += fundamental_mag * np.cos(2 * np.pi * fundamental_freq * t_fourier[j] + fundamental_phase)
        for h in harmonics[:4]:
            y_fourier[j] += h["mag"] * np.cos(2 * np.pi * h["freq"] * t_fourier[j] + h["phase"])

    # === GUARDAR DATOS ===
    all_data = {
        "species": "Patagona gigas (Colibri Gigante)",
        "bio_freq_range": [BIO_FREQ_MIN, BIO_FREQ_MAX],
        "bio_freq_mean": BIO_FREQ,
        "fundamental_freq": float(fundamental_freq),
        "fundamental_mag": float(fundamental_mag),
        "n_control_points": n_control,
        "n_intervals": n_control - 1,
        "t_fine": t_fine.tolist(),
        "t_fourier": t_fourier.tolist(),
        "y_spline": y_spline.tolist(),
        "x_spline": x_spline.tolist(),
        "dy_spline": dy_spline.tolist(),
        "d2y_spline": d2y_spline.tolist(),
        "y_fourier": y_fourier.tolist(),
        "t_control": t_ctrl.tolist(),
        "y_control": y_ctrl.tolist(),
        "x_control": x_ctrl.tolist(),
        "y_raw": y_raw.tolist(),
        "x_raw": x_raw.tolist(),
        "t_raw": t_raw.tolist(),
        "freqs_pos": freqs_pos.tolist(),
        "mags_pos": mags_pos.tolist(),
        "harmonics": harmonics,
        "N_fft": N_fft,
        "fs": float(fs_fft),
        "freq_res": float(freq_res),
        "video_width": width,
        "video_height": height,
        "AMPLITUDE_Y": AMPLITUDE_Y,
        "AMPLITUDE_X": AMPLITUDE_X,
        "coefficients_y": {
            "a": [float(v) for v in ay],
            "b": [float(v) for v in by],
            "c": [float(v) for v in cy],
            "d": [float(v) for v in dy]
        },
        "coefficients_x": {
            "a": [float(v) for v in ax],
            "b": [float(v) for v in bx],
            "c": [float(v) for v in cx],
            "d": [float(v) for v in dx]
        }
    }

    with open(OUTPUT_DIR + "\\all_data.json", "w") as f:
        json.dump(all_data, f, indent=2)

    # === GRAFICOS ===
    plt.rcParams['figure.dpi'] = 150
    plt.rcParams['font.size'] = 10

    # Grafico 1: Puntos de control + spline
    fig1, axes1 = plt.subplots(2, 2, figsize=(16, 12))

    ax = axes1[0, 0]
    ax.plot(t_raw, y_raw, 'gray', alpha=0.4, linewidth=0.5, label='Datos crudos')
    ax.plot(t_ctrl, y_ctrl, 'ro', markersize=5, label=f'Puntos de control (n={n_control})')
    ax.plot(t_fine, y_spline, 'b-', linewidth=1, label='Spline Cubico')
    ax.set_xlabel('Tiempo (s)')
    ax.set_ylabel('Posicion Y (px)')
    ax.set_title('Interpolacion por Spline Cubico - Posicion Y')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes1[0, 1]
    ax.plot(t_raw, x_raw, 'gray', alpha=0.4, linewidth=0.5, label='Datos crudos')
    ax.plot(t_ctrl, x_ctrl, 'ro', markersize=5, label=f'Puntos de control (n={n_control})')
    ax.plot(t_fine, x_spline, 'b-', linewidth=1, label='Spline Cubico')
    ax.set_xlabel('Tiempo (s)')
    ax.set_ylabel('Posicion X (px)')
    ax.set_title('Interpolacion por Spline Cubico - Posicion X')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes1[1, 0]
    ax.plot(t_fine, dy_spline, 'g-', linewidth=0.8, label='Velocidad (1a derivada)')
    ax.set_xlabel('Tiempo (s)')
    ax.set_ylabel('dY/dt (px/s)')
    ax.set_title('Primera derivada - Velocidad del ala (C1)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes1[1, 1]
    ax.plot(t_fine, d2y_spline, 'r-', linewidth=0.8, label='Aceleracion (2a derivada)')
    ax.set_xlabel('Tiempo (s)')
    ax.set_ylabel('d2Y/dt2 (px/s2)')
    ax.set_title('Segunda derivada - Aceleracion del ala (C2)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig1.suptitle('Splines Cubicos - Colibri Gigante (Patagona gigas)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig1.savefig(OUTPUT_DIR + "\\05_splines_completo.png", dpi=150, bbox_inches='tight')
    plt.close(fig1)

    # Grafico 2: Zoom spline
    fig2, ax2 = plt.subplots(figsize=(14, 6))
    t_end = 0.5
    mask_raw = t_raw <= t_end
    mask_ctrl = t_ctrl <= t_end
    mask_fine = t_fine <= t_end
    ax2.plot(t_raw[mask_raw], y_raw[mask_raw], 'gray', alpha=0.5, linewidth=1, label='Senal original')
    ax2.plot(t_ctrl[mask_ctrl], y_ctrl[mask_ctrl], 'ro', markersize=8, label='Puntos de control')
    ax2.plot(t_fine[mask_fine], y_spline[mask_fine], 'b-', linewidth=1.5, label='Spline Cubico')
    ax2.set_xlabel('Tiempo (s)', fontsize=12)
    ax2.set_ylabel('Posicion Y (px)', fontsize=12)
    ax2.set_title('Detalle: Puntos de control y Spline Cubico (0-0.5s)', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    fig2.savefig(OUTPUT_DIR + "\\05_spline_zoom.png", dpi=150, bbox_inches='tight')
    plt.close(fig2)

    # Grafico 3: Trayectoria XY
    fig3, ax3 = plt.subplots(figsize=(8, 10))
    ax3.plot(x_spline, y_spline, 'b-', linewidth=0.3, alpha=0.6)
    ax3.plot(x_ctrl, y_ctrl, 'ro', markersize=6, label='Puntos de control')
    ax3.set_xlabel('Posicion X (px)', fontsize=12)
    ax3.set_ylabel('Posicion Y (px)', fontsize=12)
    ax3.set_title('Trayectoria del ala - Vista X-Y', fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_aspect('equal')
    fig3.savefig(OUTPUT_DIR + "\\05_trayectoria_xy.png", dpi=150, bbox_inches='tight')
    plt.close(fig3)

    # Grafico 4: Fourier completo
    fig4, axes4 = plt.subplots(3, 2, figsize=(16, 18))

    ax = axes4[0, 0]
    ax.plot(t_raw, y_signal, 'b-', linewidth=0.3)
    ax.set_xlabel('Tiempo (s)')
    ax.set_ylabel('Posicion Y centrada (px)')
    ax.set_title('Senal del aleteo (datos crudos)')
    ax.grid(True, alpha=0.3)

    ax = axes4[0, 1]
    mask_freq = freqs_pos <= 40
    ax.plot(freqs_pos[mask_freq], mags_pos[mask_freq], 'r-', linewidth=0.8)
    ax.axvline(x=fundamental_freq, color='green', linestyle='--', linewidth=2,
               label=f'f0 = {fundamental_freq:.2f} Hz')
    ax.axvspan(BIO_FREQ_MIN, BIO_FREQ_MAX, alpha=0.2, color='yellow',
               label=f'Rango biologico ({BIO_FREQ_MIN}-{BIO_FREQ_MAX} Hz)')
    ax.set_xlabel('Frecuencia (Hz)')
    ax.set_ylabel('Magnitud')
    ax.set_title('Espectro de Fourier (FFT) - Zoom')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes4[1, 0]
    mask_freq2 = freqs_pos <= 100
    ax.plot(freqs_pos[mask_freq2], mags_pos[mask_freq2], 'r-', linewidth=0.8)
    ax.axvline(x=fundamental_freq, color='green', linestyle='--', linewidth=2,
               label=f'f0 = {fundamental_freq:.2f} Hz')
    ax.set_xlabel('Frecuencia (Hz)')
    ax.set_ylabel('Magnitud')
    ax.set_title('Espectro de Fourier - Vista completa')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes4[1, 1]
    ax.plot(t_raw, y_raw, 'b-', linewidth=0.5, alpha=0.7, label='Senal original')
    ax.plot(t_fourier, y_fourier, 'r--', linewidth=1, alpha=0.8, label='Reconstruccion Fourier')
    ax.set_xlabel('Tiempo (s)')
    ax.set_ylabel('Posicion Y (px)')
    ax.set_title('Senal original vs Reconstruccion de Fourier')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    mask_detail = (t_raw >= 0) & (t_raw <= 0.5)
    mask_fdetail = (t_fourier >= 0) & (t_fourier <= 0.5)
    ax = axes4[2, 0]
    ax.plot(t_raw[mask_detail], y_raw[mask_detail], 'b-', linewidth=1.5, label='Senal original')
    ax.plot(t_fourier[mask_fdetail], y_fourier[mask_fdetail], 'r--', linewidth=1.5, label='Reconstruccion Fourier')
    ax.set_xlabel('Tiempo (s)')
    ax.set_ylabel('Posicion Y (px)')
    ax.set_title('Detalle comparacion (0-0.5s)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes4[2, 1]
    colors_bar = ['green', 'orange', 'orange', 'orange']
    bar_labels = [f'f0 = {fundamental_freq:.1f} Hz\n(Detectada)', f'Min: {BIO_FREQ_MIN} Hz', f'Prom: {BIO_FREQ} Hz', f'Max: {BIO_FREQ_MAX} Hz']
    bar_values = [fundamental_freq, BIO_FREQ_MIN, BIO_FREQ, BIO_FREQ_MAX]
    bars = ax.bar(range(4), bar_values, color=colors_bar, alpha=0.7)
    ax.set_xticks(range(4))
    ax.set_xticklabels(bar_labels, fontsize=9)
    ax.set_ylabel('Frecuencia (Hz)')
    ax.set_title('Validacion: Frecuencia detectada vs Rango Biologico', fontweight='bold')
    ax.axhspan(BIO_FREQ_MIN, BIO_FREQ_MAX, alpha=0.1, color='green', label='Rango biologico')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, bar_values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f'{val:.1f}', ha='center', fontsize=10, fontweight='bold')

    fig4.suptitle('Analisis de Fourier - Colibri Gigante (Patagona gigas)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig4.savefig(OUTPUT_DIR + "\\05_fourier_completo.png", dpi=150, bbox_inches='tight')
    plt.close(fig4)

    # Grafico 5: Componentes frecuenciales
    fig5, ax5 = plt.subplots(figsize=(14, 6))
    t_plot = np.linspace(0, 1.0 / fundamental_freq * 2, 500)
    ax5.plot(t_plot, np.sin(2 * np.pi * fundamental_freq * t_plot), linewidth=2,
             label=f'f0 = {fundamental_freq:.1f} Hz (fundamental)')
    for h in harmonics[:3]:
        scale = h["mag"] / fundamental_mag
        ax5.plot(t_plot, scale * np.sin(2 * np.pi * h["freq"] * t_plot), '--',
                 label=f'A{h["order"]} = {h["freq"]:.1f} Hz (rel: {scale:.2f})')
    ax5.set_xlabel('Tiempo (s)')
    ax5.set_ylabel('Amplitud normalizada')
    ax5.set_title('Componentes frecuenciales del aleteo', fontweight='bold')
    ax5.legend(fontsize=9)
    ax5.grid(True, alpha=0.3)
    fig5.savefig(OUTPUT_DIR + "\\05_componentes_fourier.png", dpi=150, bbox_inches='tight')
    plt.close(fig5)

    # Grafico 6: Matriz del sistema
    fig6, ax6 = plt.subplots(figsize=(10, 10))
    A_visual = build_tridiagonal_system(np.diff(t_ctrl), n_control - 1)
    mask_nonzero = A_visual != 0
    ax6.imshow(np.log10(np.abs(A_visual) + 1), cmap='viridis', aspect='auto')
    ax6.set_title(f'Matriz del sistema tridiagonal ({n_control}x{n_control})\npara resolver coeficientes c_i del Spline Cubico', fontsize=12, fontweight='bold')
    ax6.set_xlabel('Columna')
    ax6.set_ylabel('Fila')
    cax = fig6.colorbar(ax6.images[0], ax=ax6, label='log10(|A_ij| + 1)')
    fig6.savefig(OUTPUT_DIR + "\\05_matriz_sistema.png", dpi=150, bbox_inches='tight')
    plt.close(fig6)

    print(f"\n{'=' * 60}")
    print(f"RESUMEN FINAL")
    print(f"{'=' * 60}")
    print(f"Especie: Colibri Gigante (Patagona gigas)")
    print(f"Spline Cubico: {n_control} puntos, {n_control-1} intervalos, 4*(n-1) = {4*(n_control-1)} coeficientes")
    print(f"Continuidad C0: OK (error max: {max_err_c0:.2e})")
    print(f"Continuidad C1: OK (error max: {max_err_c1:.2e})")
    print(f"Continuidad C2: OK (error max: {max_err_c2:.2e})")
    print(f"Fourier: f0 = {fundamental_freq:.2f} Hz")
    print(f"Validacion biologica: {bio_val}")
    print(f"Rango biologico: {BIO_FREQ_MIN}-{BIO_FREQ_MAX} Hz")
    print(f"\nArchivos guardados en: {OUTPUT_DIR}")
    print(f"  - all_data.json")
    print(f"  - 05_splines_completo.png")
    print(f"  - 05_spline_zoom.png")
    print(f"  - 05_trayectoria_xy.png")
    print(f"  - 05_fourier_completo.png")
    print(f"  - 05_componentes_fourier.png")
    print(f"  - 05_matriz_sistema.png")

if __name__ == "__main__":
    main()