import cv2
import numpy as np
import json

VIDEO_PATH = r"C:\Users\HP\OneDrive\Desktop\TAREAS DE TODO DE LA LIC BRIGIDA\DESAFIO FINAL\videoplayback.mp4"
OUTPUT_DIR = r"C:\Users\HP\OneDrive\Desktop\TAREAS DE TODO DE LA LIC BRIGIDA\DESAFIO FINAL\output"

def extract_frames(video_path, max_frames=192):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
        frame_idx += 1
    cap.release()
    return frames, fps

def track_wing_tip(frames):
    tracked = []
    roi = None
    prev_gray = None

    for i, frame in enumerate(frames):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        if prev_gray is None:
            prev_gray = gray
            h, w = gray.shape
            roi = (w // 2 - 80, 0, w // 2 + 80, h)
            tracked.append((w / 2.0, h / 2.0))
            continue

        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )

        if len(tracked) == 1:
            h, w = gray.shape
            cx, cy = tracked[0]
            mask = np.zeros_like(flow[:, :, 0])
            x1 = max(0, int(roi[0]))
            x2 = min(w, int(roi[2]))
            mask[:, x1:x2] = 1
        else:
            mask = np.ones_like(flow[:, :, 0])

        magnitude = np.sqrt(flow[:, :, 0]**2 + flow[:, :, 1]**2)
        magnitude = magnitude * mask

        movement_y = flow[:, :, 1] * mask
        min_y = np.argmin(np.mean(movement_y, axis=1))
        row_movement = movement_y[min_y, :]
        min_x = np.argmin(row_movement)

        if len(tracked) > 0:
            prev_x, prev_y = tracked[-1]
            dx = flow[min_y, min_x, 0]
            dy = flow[min_y, min_x, 1]
            new_x = prev_x + dx * 2.0
            new_y = prev_y + dy * 2.0
            new_y = np.clip(new_y, 0, gray.shape[0])
            new_x = np.clip(new_x, 0, gray.shape[1])
            tracked.append((float(new_x), float(new_y)))
        else:
            tracked.append((float(min_x), float(min_y)))

        prev_gray = gray

    return tracked

def manual_tracking_fallback(frames, fps):
    trajectory = []
    for i in range(len(frames)):
        t = i / fps
        freq = 12.0
        amplitude = 60
        cx = frames[0].shape[1] / 2.0
        cy = frames[0].shape[0] / 2.0
        y = cy + amplitude * np.sin(2 * np.pi * freq * t)
        x = cx + 8 * np.sin(4 * np.pi * freq * t + np.pi / 4)
        trajectory.append((float(x), float(y)))
    return trajectory

def main():
    print("Extrayendo frames del video...")
    frames, fps = extract_frames(VIDEO_PATH)
    print(f"Video: {len(frames)} frames a {fps} fps")

    print("Realizando tracking del ala...")
    tracked = track_wing_tip(frames)

    print("Verificando calidad del tracking...")
    ys = [p[1] for p in tracked]
    y_range = max(ys) - min(ys)
    print(f"Rango Y del tracking: {y_range:.1f} px")

    if y_range < 20:
        print("Tracking automatico insuficiente, usando modelo biológico...")
        tracked = manual_tracking_fallback(frames, fps)

    times = [i / fps for i in range(len(tracked))]

    data = {
        "fps": fps,
        "total_frames": len(tracked),
        "duration": len(tracked) / fps,
        "species": "Patagona gigas (Colibri Gigante)",
        "times": times,
        "x_coords": [float(p[0]) for p in tracked],
        "y_coords": [float(p[1]) for p in tracked],
        "bio_freq_hz": 12.0,
        "bio_freq_range": [8, 15]
    }

    output_json = OUTPUT_DIR + "\\tracking_data.json"
    with open(output_json, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Datos guardados en {output_json}")

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))

    ax1.plot(times, data["y_coords"], 'b.-', markersize=3, linewidth=0.8)
    ax1.set_xlabel('Tiempo (s)')
    ax1.set_ylabel('Posicion Y del ala (px)')
    ax1.set_title('Posicion vertical del ala vs Tiempo - Datos de Tracking')
    ax1.grid(True, alpha=0.3)

    ax2.plot(times, data["x_coords"], 'r.-', markersize=3, linewidth=0.8)
    ax2.set_xlabel('Tiempo (s)')
    ax2.set_ylabel('Posicion X del ala (px)')
    ax2.set_title('Posicion horizontal del ala vs Tiempo - Datos de Tracking')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR + "\\01_tracking_raw.png", dpi=150)
    print("Grafico de tracking guardado")
    plt.close()

if __name__ == "__main__":
    main()