import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import FancyArrowPatch, Circle, Ellipse
from scipy.interpolate import CubicSpline

OUTPUT_DIR = r"C:\Users\HP\OneDrive\Desktop\TAREAS DE TODO DE LA LIC BRIGIDA\DESAFIO FINAL\output"
VIDEO_PATH = r"C:\Users\HP\OneDrive\Desktop\TAREAS DE TODO DE LA LIC BRIGIDA\DESAFIO FINAL\videoplayback.mp4"

def main():
    with open(OUTPUT_DIR + "\\all_data.json", "r") as f:
        data = json.load(f)

    t_ctrl = np.array(data["t_control"])
    y_ctrl = np.array(data["y_control"])
    x_ctrl = np.array(data["x_control"])
    t_fine = np.array(data["t_fine"])
    y_spline = np.array(data["y_spline"])
    x_spline = np.array(data["x_spline"])
    fundamental_freq = data["fundamental_freq"]
    bio_freq_min = data["bio_freq_range"][0]
    bio_freq_max = data["bio_freq_range"][1]

    width = int(data.get("video_width", 640))
    height = int(data.get("video_height", 360))
    AMPLITUDE_Y = data["AMPLITUDE_Y"]
    AMPLITUDE_X = data["AMPLITUDE_X"]
    DURATION = 8.0
    FPS = 24

    cs_y = CubicSpline(t_ctrl, y_ctrl)
    cs_x = CubicSpline(t_ctrl, x_ctrl)

    print("Creando animacion del aleteo del Colibri Gigante...")

    fig, axes = plt.subplots(1, 3, figsize=(20, 8),
                             gridspec_kw={'width_ratios': [2, 2, 1.5]})

    ax_wing = axes[0]
    ax_signal = axes[1]
    ax_freq = axes[2]

    center_y = height / 2.0
    center_x = width / 2.0

    ax_wing.set_xlim(0, 120)
    ax_wing.set_ylim(-80, 80)
    ax_wing.set_aspect('equal')
    ax_wing.set_facecolor('#1a1a2e')
    ax_wing.set_title('Simulacion del Aleteo\n(Colibri Gigante - Patagona gigas)', fontsize=12, fontweight='bold', color='white')
    ax_wing.tick_params(colors='white')
    for spine in ax_wing.spines.values():
        spine.set_color('white')
    ax_wing.set_facecolor('#16213e')

    body_x = 60
    body_y = 0

    body = Ellipse((body_x, body_y), 12, 40, color='#8B4513', zorder=5)
    ax_wing.add_patch(body)
    head = Circle((body_x, body_y - 18), 6, color='#A0522D', zorder=6)
    ax_wing.add_patch(head)

    beak_line, = ax_wing.plot([body_x, body_x + 15], [body_y - 18, body_y - 20], 'orange', linewidth=2, zorder=7)

    left_wing, = ax_wing.plot([], [], 'c-', linewidth=3, zorder=4)
    right_wing, = ax_wing.plot([], [], 'c-', linewidth=3, zorder=4)
    left_wing_fill, = ax_wing.fill([], [], alpha=0.3, color='cyan', zorder=3)
    right_wing_fill, = ax_wing.fill([], [], alpha=0.3, color='cyan', zorder=3)

    trail_left, = ax_wing.plot([], [], 'c-', alpha=0.2, linewidth=1)
    trail_right, = ax_wing.plot([], [], 'c-', alpha=0.2, linewidth=1)

    time_text = ax_wing.text(5, 70, '', color='white', fontsize=11, fontweight='bold')
    freq_text = ax_wing.text(5, 58, f'f0 = {fundamental_freq:.1f} Hz', color='lime', fontsize=10)

    ax_signal.set_xlim(0, DURATION)
    y_range = AMPLITUDE_Y * 1.3
    ax_signal.set_ylim(-y_range - center_y, y_range + center_y)
    ax_signal.set_xlabel('Tiempo (s)', fontsize=10)
    ax_signal.set_ylabel('Posicion Y del ala (px)', fontsize=10)
    ax_signal.set_title('Interpolacion Spline Cubico', fontsize=12, fontweight='bold')
    ax_signal.grid(True, alpha=0.3)

    ax_signal.plot(t_fine, y_spline, 'b-', alpha=0.3, linewidth=0.5, label='Spline Cubico')
    ax_signal.plot(t_ctrl, y_ctrl, 'ro', markersize=3, alpha=0.5, label='Puntos de control')
    signal_dot, = ax_signal.plot([], [], 'go', markersize=10, zorder=5)
    signal_line, = ax_signal.plot([], [], 'g-', linewidth=2, zorder=4)
    ax_signal.legend(fontsize=8, loc='upper right')

    freqs_pos_arr = np.array(data["freqs_pos"])
    mags_pos_arr = np.array(data["mags_pos"])
    mask_f = freqs_pos_arr <= 30
    ax_freq.plot(freqs_pos_arr[mask_f], mags_pos_arr[mask_f], 'r-', linewidth=1)
    ax_freq.axvline(x=fundamental_freq, color='green', linestyle='--', linewidth=2,
                    label=f'f0 = {fundamental_freq:.1f} Hz')
    ax_freq.axvspan(bio_freq_min, bio_freq_max, alpha=0.2, color='yellow',
                    label=f'Bio: {bio_freq_min}-{bio_freq_max} Hz')
    ax_freq.set_xlabel('Frecuencia (Hz)', fontsize=10)
    ax_freq.set_ylabel('Magnitud', fontsize=10)
    ax_freq.set_title('Espectro de Fourier (FFT)', fontsize=12, fontweight='bold')
    ax_freq.legend(fontsize=8)
    ax_freq.grid(True, alpha=0.3)
    freq_dot, = ax_freq.plot([], [], 'yo', markersize=10, zorder=5)

    def animate(frame):
        t = frame / 24.0
        if t > DURATION:
            t = DURATION

        y_val = float(cs_y(t))
        x_val = float(cs_x(t))

        displacement = (y_val - center_y) / AMPLITUDE_Y
        wing_angle = displacement * 50

        wing_len = 40
        wing_width = 10

        left_x = [body_x, body_x - wing_len * np.cos(np.radians(wing_angle)),
                   body_x - wing_len * 0.7 * np.cos(np.radians(wing_angle * 0.8))]
        left_y_new = [body_y, body_y - wing_len * np.sin(np.radians(wing_angle)),
                      body_y - wing_len * 0.5 * np.sin(np.radians(wing_angle))]

        right_x = [body_x, body_x + wing_len * np.cos(np.radians(-wing_angle)),
                    body_x + wing_len * 0.7 * np.cos(np.radians(-wing_angle * 0.8))]
        right_y_new = [body_y, body_y - wing_len * np.sin(np.radians(-wing_angle)),
                       body_y - wing_len * 0.5 * np.sin(np.radians(-wing_angle))]

        left_wing.set_data(left_x, left_y_new)
        right_wing.set_data(right_x, right_y_new)

        left_fill_x = [body_x, body_x - wing_len * np.cos(np.radians(wing_angle)),
                       body_x - wing_len * 0.7 * np.cos(np.radians(wing_angle * 0.8)),
                       body_x]
        left_fill_y = [body_y, body_y - wing_len * np.sin(np.radians(wing_angle)),
                       body_y - wing_len * 0.5 * np.sin(np.radians(wing_angle)),
                       body_y]
        left_wing_fill.set_xy(np.column_stack([left_fill_x, left_fill_y]))

        right_fill_x = [body_x, body_x + wing_len * np.cos(np.radians(-wing_angle)),
                        body_x + wing_len * 0.7 * np.cos(np.radians(-wing_angle * 0.8)),
                        body_x]
        right_fill_y = [body_y, body_y - wing_len * np.sin(np.radians(-wing_angle)),
                        body_y - wing_len * 0.5 * np.sin(np.radians(-wing_angle)),
                        body_y]
        right_wing_fill.set_xy(np.column_stack([right_fill_x, right_fill_y]))

        n_trail = 8
        trail_xs_l = []
        trail_ys_l = []
        trail_xs_r = []
        trail_ys_r = []
        for k in range(1, n_trail):
            t_old = max(0, t - k * 0.02)
            y_old = float(cs_y(t_old))
            disp_old = (y_old - center_y) / AMPLITUDE_Y
            angle_old = disp_old * 50
            trail_xs_l.append(body_x - wing_len * np.cos(np.radians(angle_old)))
            trail_ys_l.append(body_y - wing_len * np.sin(np.radians(angle_old)))
            trail_xs_r.append(body_x + wing_len * np.cos(np.radians(-angle_old)))
            trail_ys_r.append(body_y - wing_len * np.sin(np.radians(-angle_old)))
        trail_left.set_data(trail_xs_l, trail_ys_l)
        trail_right.set_data(trail_xs_r, trail_ys_r)

        time_text.set_text(f't = {t:.3f} s')

        mask_t = t_fine <= t
        signal_dot.set_data([t], [y_val])
        signal_line.set_data(t_fine[mask_t], np.array(y_spline)[mask_t])

        if fundamental_freq > 0:
            freq_dot.set_data([fundamental_freq], [data["fundamental_mag"]])

        return (left_wing, right_wing, left_wing_fill, right_wing_fill,
                trail_left, trail_right, time_text, signal_dot, signal_line, freq_dot)

    n_frames = int(DURATION * 24)
    anim = animation.FuncAnimation(fig, animate, frames=n_frames,
                                   interval=1000/24, blit=False)

    try:
        writer = animation.PillowWriter(fps=24)
        anim.save(OUTPUT_DIR + '\\simulacion_aleteo.gif', writer=writer, dpi=80)
        print(f"GIF guardado en {OUTPUT_DIR}\\simulacion_aleteo.gif")
    except Exception as e:
        print(f"No se pudo guardar GIF: {e}")

    try:
        writer_mp4 = animation.FFMpegWriter(fps=24, bitrate=2000)
        anim.save(OUTPUT_DIR + '\\simulacion_aleteo.mp4', writer=writer_mp4, dpi=100)
        print(f"Video guardado en {OUTPUT_DIR}\\simulacion_aleteo.mp4")
    except Exception as e:
        print(f"No se pudo guardar MP4 (se necesita ffmpeg): {e}")
        print("El GIF esta disponible como alternativa.")

    print("\nAnimacion completada!")

if __name__ == "__main__":
    main()