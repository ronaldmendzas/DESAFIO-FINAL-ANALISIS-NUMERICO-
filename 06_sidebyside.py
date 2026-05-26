import numpy as np
import json
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.interpolate import CubicSpline

OUTPUT_DIR = r"C:\Users\HP\OneDrive\Desktop\TAREAS DE TODO DE LA LIC BRIGIDA\DESAFIO FINAL\output"
VIDEO_PATH = r"C:\Users\HP\OneDrive\Desktop\TAREAS DE TODO DE LA LIC BRIGIDA\DESAFIO FINAL\videoplayback.mp4"
RESULT_DIR = r"C:\Users\HP\OneDrive\Desktop\TAREAS DE TODO DE LA LIC BRIGIDA\DESAFIO FINAL\output\frames_sidebyside"

import os
os.makedirs(RESULT_DIR, exist_ok=True)

def main():
    with open(OUTPUT_DIR + "\\all_data.json", "r") as f:
        data = json.load(f)

    t_ctrl = np.array(data["t_control"])
    y_ctrl = np.array(data["y_control"])
    x_ctrl = np.array(data["x_control"])
    y_spline = np.array(data["y_spline"])
    x_spline = np.array(data["x_spline"])
    t_fine = np.array(data["t_fine"])
    fundamental_freq = data["fundamental_freq"]
    AMPLITUDE_Y = data["AMPLITUDE_Y"]
    AMPLITUDE_X = data["AMPLITUDE_X"]

    width = int(data.get("video_width", 360))
    height = int(data.get("video_height", 640))
    DURATION = 3.0
    FPS = 24
    N_FRAMES = int(DURATION * FPS)
    center_x = width / 2.0
    center_y = height / 2.0

    cs_y = CubicSpline(t_ctrl, y_ctrl)
    cs_x = CubicSpline(t_ctrl, x_ctrl)

    cap = cv2.VideoCapture(VIDEO_PATH)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print("Generando frames de comparacion lado a lado...")
    print(f"Video: {width}x{height} a {video_fps} fps, {total_video_frames} frames")

    sim_w = width
    sim_h = height

    for frame_num in range(N_FRAMES):
        t = frame_num / FPS
        video_frame_num = int(t * video_fps)
        video_frame_num = min(video_frame_num, total_video_frames - 1)

        cap.set(cv2.CAP_PROP_POS_FRAMES, video_frame_num)
        ret, video_frame = cap.read()
        if not ret:
            break

        sim_frame = np.ones((sim_h, sim_w, 3), dtype=np.uint8) * 30

        y_val = float(cs_y(t))
        x_val = float(cs_x(t))
        displacement = (y_val - center_y) / AMPLITUDE_Y

        wing_angle = displacement * 50
        body_cx, body_cy = sim_w // 2, sim_h // 2

        body_pts = np.array([
            [body_cx - 8, body_cy - 25],
            [body_cx + 8, body_cy - 25],
            [body_cx + 12, body_cy + 20],
            [body_cx - 12, body_cy + 20]
        ], dtype=np.int32)
        cv2.fillPoly(sim_frame, [body_pts], (139, 90, 43))

        head_center = (body_cx, body_cy - 30)
        cv2.circle(sim_frame, head_center, 8, (165, 82, 45), -1)

        beak_end = (body_cx + 25, body_cy - 33)
        cv2.line(sim_frame, head_center, beak_end, (0, 200, 255), 2)

        eye_center = (body_cx + 4, body_cy - 32)
        cv2.circle(sim_frame, eye_center, 2, (0, 0, 0), -1)

        wing_len = 80
        angle_rad = np.radians(wing_angle)

        l_wing_pts = np.array([
            [body_cx, body_cy],
            [int(body_cx - wing_len * np.cos(angle_rad * 0.5)),
             int(body_cy - wing_len * np.sin(angle_rad))],
            [int(body_cx - wing_len * 0.6 * np.cos(angle_rad * 0.3)),
             int(body_cy - wing_len * 0.3 * np.sin(angle_rad))],
            [body_cx, body_cy]
        ], dtype=np.int32)
        cv2.fillPoly(sim_frame, [l_wing_pts], (0, 180, 180))
        cv2.polylines(sim_frame, [l_wing_pts], True, (0, 255, 255), 1)

        r_wing_pts = np.array([
            [body_cx, body_cy],
            [int(body_cx + wing_len * np.cos(-angle_rad * 0.5)),
             int(body_cy - wing_len * np.sin(-angle_rad))],
            [int(body_cx + wing_len * 0.6 * np.cos(-angle_rad * 0.3)),
             int(body_cy - wing_len * 0.3 * np.sin(-angle_rad))],
            [body_cx, body_cy]
        ], dtype=np.int32)
        cv2.fillPoly(sim_frame, [r_wing_pts], (0, 180, 180))
        cv2.polylines(sim_frame, [r_wing_pts], True, (0, 255, 255), 1)

        wing_tip_y = int(body_cy - wing_len * np.sin(angle_rad))
        cv2.circle(sim_frame, (int(body_cx - wing_len * np.cos(angle_rad * 0.5)), wing_tip_y), 4, (0, 255, 0), -1)

        sim_frame_small = cv2.resize(sim_frame, (width, height))
        video_frame_resized = cv2.resize(video_frame, (width, height))

        combined = np.hstack([video_frame_resized, sim_frame_small])

        cv2.putText(combined, f"Video Original", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(combined, f"Simulacion Spline + Fourier", (width + 20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(combined, f"t = {t:.3f}s | f0 = {fundamental_freq:.1f} Hz", (20, height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(combined, "Colibri Gigante (Patagona gigas)", (20, height - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        fname = RESULT_DIR + f"\\frame_{frame_num:04d}.png"
        cv2.imwrite(fname, combined)

        if frame_num % 24 == 0:
            print(f"  Frame {frame_num}/{N_FRAMES} procesado")

    cap.release()
    print(f"\n{N_FRAMES} frames guardados en {RESULT_DIR}")

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))

    ax = axes[0, 0]
    ax.imshow(cv2.cvtColor(cv2.imread(RESULT_DIR + "\\frame_0000.png"), cv2.COLOR_BGR2RGB))
    ax.set_title('Lado a lado: Video vs Simulacion (t=0.0s)', fontweight='bold')
    ax.axis('off')

    ax = axes[0, 1]
    ax.imshow(cv2.cvtColor(cv2.imread(RESULT_DIR + "\\frame_0036.png"), cv2.COLOR_BGR2RGB))
    ax.set_title('Lado a lado (t=1.5s)', fontweight='bold')
    ax.axis('off')

    ax = axes[0, 2]
    ax.imshow(cv2.cvtColor(cv2.imread(RESULT_DIR + f"\\frame_{N_FRAMES-1:04d}.png"), cv2.COLOR_BGR2RGB))
    ax.set_title(f'Lado a lado (t={DURATION:.1f}s)', fontweight='bold')
    ax.axis('off')

    ax = axes[1, 0]
    t_plot = np.linspace(0, 3, 1000)
    mask_plot = t_fine <= 3
    ax.plot(t_fine[mask_plot], np.array(y_spline)[mask_plot], 'b-', linewidth=1, label='Spline Cubico')
    ax.plot(t_ctrl[t_ctrl <= 3], y_ctrl[t_ctrl <= 3], 'ro', markersize=3, label='Puntos de control')
    ax.set_xlabel('Tiempo (s)')
    ax.set_ylabel('Posicion Y (px)')
    ax.set_title('Interpolacion Spline Cubico (0-3s)', fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    freqs = np.array(data["freqs_pos"])
    mags = np.array(data["mags_pos"])
    mask_f = (freqs >= 0) & (freqs <= 30)
    ax.plot(freqs[mask_f], mags[mask_f], 'r-', linewidth=1)
    ax.axvline(x=fundamental_freq, color='green', linestyle='--', linewidth=2,
               label=f'f0 = {fundamental_freq:.1f} Hz')
    ax.axvspan(data["bio_freq_range"][0], data["bio_freq_range"][1], alpha=0.2, color='yellow',
               label=f'Rango biologico ({data["bio_freq_range"][0]}-{data["bio_freq_range"][1]} Hz)')
    ax.set_xlabel('Frecuencia (Hz)')
    ax.set_ylabel('Magnitud')
    ax.set_title('Espectro de Fourier', fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 2]
    bio_min = data["bio_freq_range"][0]
    bio_max = data["bio_freq_range"][1]
    bio_mean = data["bio_freq_mean"]
    bars = ax.bar(['Detectada\nf0', 'Bio Min', 'Bio Prom', 'Bio Max'],
                  [fundamental_freq, bio_min, bio_mean, bio_max],
                  color=['green', 'orange', 'orange', 'orange'], alpha=0.7)
    ax.axhspan(bio_min, bio_max, alpha=0.1, color='green')
    ax.set_ylabel('Frecuencia (Hz)')
    ax.set_title('Validacion Biologica', fontweight='bold')
    for bar, val in zip(bars, [fundamental_freq, bio_min, bio_mean, bio_max]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f'{val:.1f}', ha='center', fontsize=10, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle('Desafio Final: Biomecanica Matematica del Colibri Gigante (Patagona gigas)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR + "\\06_resumen_final.png", dpi=150, bbox_inches='tight')
    print(f"Resumen final guardado en {OUTPUT_DIR}\\06_resumen_final.png")
    plt.close()

    print("\n=== GENERACION COMPLETADA ===")

if __name__ == "__main__":
    main()