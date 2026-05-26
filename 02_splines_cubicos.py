import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUTPUT_DIR = r"C:\Users\HP\OneDrive\Desktop\TAREAS DE TODO DE LA LIC BRIGIDA\DESAFIO FINAL\output"

def cubic_spline_natural(x_pts, y_pts):
    n = len(x_pts) - 1
    h = np.diff(x_pts)

    A = np.zeros((n + 1, n + 1))
    b = np.zeros(n + 1)

    for i in range(1, n):
        A[i, i - 1] = h[i - 1]
        A[i, i] = 2 * (h[i - 1] + h[i])
        A[i, i + 1] = h[i]
        b[i] = 3 * ((y_pts[i + 1] - y_pts[i]) / h[i] -
                     (y_pts[i] - y_pts[i - 1]) / h[i - 1])

    A[0, 0] = 1
    A[n, n] = 1
    b[0] = 0
    b[n] = 0

    c_coeffs = np.linalg.solve(A, b)

    a = y_pts.copy()
    b_coeffs = np.zeros(n)
    d_coeffs = np.zeros(n)

    for i in range(n):
        b_coeffs[i] = ((y_pts[i + 1] - y_pts[i]) / h[i] -
                        h[i] * (2 * c_coeffs[i] + c_coeffs[i + 1]) / 3)
        d_coeffs[i] = (c_coeffs[i + 1] - c_coeffs[i]) / (3 * h[i])

    return a, b_coeffs, c_coeffs, d_coeffs

def evaluate_spline(x_pts, a, b, c, d, x_eval):
    y_eval = np.zeros_like(x_eval)
    n = len(x_pts) - 1

    for j, x in enumerate(x_eval):
        i = np.searchsorted(x_pts, x) - 1
        i = max(0, min(i, n - 1))
        dx = x - x_pts[i]
        y_eval[j] = a[i] + b[i] * dx + c[i] * dx**2 + d[i] * dx**3

    return y_eval

def evaluate_spline_deriv(x_pts, a, b, c, d, x_eval, order=1):
    result = np.zeros_like(x_eval)
    n = len(x_pts) - 1

    for j, x in enumerate(x_eval):
        i = np.searchsorted(x_pts, x) - 1
        i = max(0, min(i, n - 1))
        dx = x - x_pts[i]
        if order == 1:
            result[j] = b[i] + 2 * c[i] * dx + 3 * d[i] * dx**2
        elif order == 2:
            result[j] = 2 * c[i] + 6 * d[i] * dx

    return result

def subsample_points(times, coords, n_points=30):
    indices = np.linspace(0, len(times) - 1, n_points, dtype=int)
    x_sub = [times[i] for i in indices]
    y_sub = [coords[i] for i in indices]
    return np.array(x_sub), np.array(y_sub), indices

def main():
    with open(OUTPUT_DIR + "\\tracking_data.json", "r") as f:
        data = json.load(f)

    times = np.array(data["times"])
    y_coords = np.array(data["y_coords"])
    x_coords = np.array(data["x_coords"])

    n_control = 40
    t_sub, y_sub, idx_sub = subsample_points(times, y_coords, n_control)
    t_sub_x, x_sub, idx_sub_x = subsample_points(times, x_coords, n_control)

    print("Construyendo sistema de ecuaciones para Splines Cubicos (Y)...")
    print(f"Puntos de control: {n_control}")
    print(f"Intervalos: {n_control - 1}")
    print(f"Coeficientes por intervalo: 4 (a, b, c, d)")
    print(f"Total de coeficientes: {4 * (n_control - 1)}")

    ay, by, cy, dy = cubic_spline_natural(t_sub, y_sub)
    ax, bx, cx, dx = cubic_spline_natural(t_sub_x, x_sub)

    print("\nVerificacion de continuidad C0, C1, C2:")
    for i in range(len(t_sub) - 2):
        t_mid = t_sub[i + 1]
        dx_val = t_mid - t_sub[i]

        y_left = ay[i] + by[i]*dx_val + cy[i]*dx_val**2 + dy[i]*dx_val**3
        y_right = ay[i+1]

        dy_left = by[i] + 2*cy[i]*dx_val + 3*dy[i]*dx_val**2
        dy_right = by[i+1]

        d2y_left = 2*cy[i] + 6*dy[i]*dx_val
        d2y_right = 2*cy[i+1]

        assert abs(y_left - y_right) < 1e-8, f"C0 falla en i={i}"
        assert abs(dy_left - dy_right) < 1e-6, f"C1 falla en i={i}"
        assert abs(d2y_left - d2y_right) < 1e-4, f"C2 falla en i={i}"

    print("Continuidad C0 (funcion): OK")
    print("Continuidad C1 (velocidad): OK")
    print("Continuidad C2 (aceleracion): OK")

    t_fine = np.linspace(times[0], times[-1], 1000)
    y_spline = evaluate_spline(t_sub, ay, by, cy, dy, t_fine)
    x_spline = evaluate_spline(t_sub_x, ax, bx, cx, dx, t_fine)

    dy_spline = evaluate_spline_deriv(t_sub, ay, by, cy, dy, t_fine, order=1)
    d2y_spline = evaluate_spline_deriv(t_sub, ay, by, cy, dy, t_fine, order=2)

    spline_data = {
        "t_control_y": t_sub.tolist(),
        "y_control": y_sub.tolist(),
        "t_control_x": t_sub_x.tolist(),
        "x_control": x_sub.tolist(),
        "coefficients_y": {
            "a": ay.tolist() if isinstance(ay, np.ndarray) else ay,
            "b": by.tolist() if isinstance(by, np.ndarray) else by,
            "c": cy.tolist() if isinstance(cy, np.ndarray) else cy,
            "d": dy.tolist() if isinstance(dy, np.ndarray) else dy,
        },
        "coefficients_x": {
            "a": ax.tolist() if isinstance(ax, np.ndarray) else ax,
            "b": bx.tolist() if isinstance(bx, np.ndarray) else bx,
            "c": cx.tolist() if isinstance(cx, np.ndarray) else cx,
            "d": dx.tolist() if isinstance(dx, np.ndarray) else dx,
        },
        "t_fine": t_fine.tolist(),
        "y_spline": y_spline.tolist(),
        "x_spline": x_spline.tolist(),
        "dy_spline": dy_spline.tolist(),
        "d2y_spline": d2y_spline.tolist()
    }

    with open(OUTPUT_DIR + "\\spline_data.json", "w") as f:
        json.dump(spline_data, f, indent=2)
    print(f"\nDatos de spline guardados en {OUTPUT_DIR}\\spline_data.json")

    print("\nEcuacion del Spline Cubico entre nodos i e i+1:")
    print("S_i(x) = a_i + b_i*(x - x_i) + c_i*(x - x_i)^2 + d_i*(x - x_i)^3")
    print("\nEjemplo - Primer intervalo [0]:")
    print(f"  a_0 = {ay[0]:.6f}")
    print(f"  b_0 = {by[0]:.6f}")
    print(f"  c_0 = {cy[0]:.6f}")
    print(f"  d_0 = {dy[0]:.6f}")

    # GRAFICOS
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    ax1 = axes[0, 0]
    ax1.plot(times, y_coords, 'gray', alpha=0.4, linewidth=0.5, label='Datos raw tracking')
    ax1.plot(t_sub, y_sub, 'ro', markersize=5, label=f'Puntos de control (n={n_control})')
    ax1.plot(t_fine, y_spline, 'b-', linewidth=1.5, label='Spline Cubico')
    ax1.set_xlabel('Tiempo (s)')
    ax1.set_ylabel('Posicion Y (px)')
    ax1.set_title('Interpolacion por Spline Cubico - Posicion Y del ala')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2 = axes[0, 1]
    ax2.plot(times, x_coords, 'gray', alpha=0.4, linewidth=0.5, label='Datos raw tracking')
    ax2.plot(t_sub_x, x_sub, 'ro', markersize=5, label=f'Puntos de control (n={n_control})')
    ax2.plot(t_fine, x_spline, 'b-', linewidth=1.5, label='Spline Cubico')
    ax2.set_xlabel('Tiempo (s)')
    ax2.set_ylabel('Posicion X (px)')
    ax2.set_title('Interpolacion por Spline Cubico - Posicion X del ala')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    ax3 = axes[1, 0]
    ax3.plot(t_fine, dy_spline, 'g-', linewidth=1, label='Velocidad (C1)')
    ax3.set_xlabel('Tiempo (s)')
    ax3.set_ylabel('dY/dt (px/s)')
    ax3.set_title('Primera derivada del Spline - Velocidad del ala')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    ax4 = axes[1, 1]
    ax4.plot(t_fine, d2y_spline, 'r-', linewidth=1, label='Aceleracion (C2)')
    ax4.set_xlabel('Tiempo (s)')
    ax4.set_ylabel('d2Y/dt2 (px/s2)')
    ax4.set_title('Segunda derivada del Spline - Aceleracion del ala')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.suptitle('Splines Cubicos - Biomecanica del Colibri Gigante (Patagona gigas)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR + "\\02_splines_cubicos.png", dpi=150, bbox_inches='tight')
    print("Grafico de splines guardado")
    plt.close()

    fig, ax = plt.subplots(figsize=(14, 8))
    ax.plot(x_coords, y_coords, 'gray', alpha=0.3, linewidth=0.5, label='Trayectoria raw')
    ax.plot(x_spline, y_spline, 'b-', linewidth=1.5, label='Trayectoria suavizada (Spline)')
    ax.plot(x_sub, y_sub, 'ro', markersize=6, label='Puntos de control')
    ax.set_xlabel('Posicion X (px)')
    ax.set_ylabel('Posicion Y (px)')
    ax.set_title('Trayectoria del ala - Vista X-Y (Spline Cubico)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    plt.savefig(OUTPUT_DIR + "\\02_trayectoria_xy.png", dpi=150, bbox_inches='tight')
    print("Grafico de trayectoria XY guardado")
    plt.close()

    print("\n=== RESUMEN SPLINES CUBICOS ===")
    print(f"Especie: Colibri Gigante (Patagona gigas)")
    print(f"Puntos de control: {n_control}")
    print(f"Intervalos: {n_control - 1}")
    print(f"Continuidad C0: Verificada")
    print(f"Continuidad C1: Verificada")
    print(f"Continuidad C2: Verificada")
    print(f"Condicion de frontera: Natural (S''=0 en extremos)")

if __name__ == "__main__":
    main()