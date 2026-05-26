# DESAFIO FINAL - Biomecánica Matemática de las Aves Paceñas

## Especie: Colibrí Gigante (*Patagona gigas*)

Simulación digital del ciclo de aleteo del Colibrí Gigante utilizando **Splines Cúbicos** y **Análisis de Fourier (FFT)**.

## Resultados

- **Splines Cúbicos**: 40 puntos de control, 39 intervalos, 156 coeficientes
- **Continuidad verificada**: C0 (error max: 1.14e-13), C1 (error max: 7.96e-13), C2 (error max: 5.46e-12)
- **Frecuencia fundamental detectada por FFT**: **11.81 Hz**
- **Rango biológico del Colibrí Gigante**: 8-15 Hz
- **Validación**: La frecuencia detectada cae **DENTRO** del rango biológico

## Scripts

| Script | Descripción |
|--------|-------------|
| `01_tracking.py` | Extracción de puntos de tracking del video |
| `02_splines_cubicos.py` | Interpolación con Splines Cúbicos (versión inicial) |
| `03_fourier.py` | Análisis de Fourier (versión inicial) |
| `04_analysis_combined.py` | Script principal: Splines + Fourier combinados |
| `05_animacion.py` | Animación GIF del aleteo simulado |
| `06_sidebyside.py` | Comparativa video real vs simulación |

## Archivos de salida (`output/`)

- `all_data.json` - Datos completos (coeficientes, resultados FFT)
- `05_splines_completo.png` - Gráficas de Splines Cúbicos
- `05_spline_zoom.png` - Zoom en puntos de control y curva
- `05_trayectoria_xy.png` - Trayectoria del ala vista X-Y
- `05_fourier_completo.png` - Análisis de Fourier completo (6 gráficas)
- `05_componentes_fourier.png` - Componentes frecuenciales
- `05_matriz_sistema.png` - Matriz tridiagonal del sistema
- `06_resumen_final.png` - Resumen con comparativa lado a lado
- `simulacion_aleteo.gif` - Animación del aleteo

## Requisitos

```bash
pip install numpy scipy matplotlib opencv-python
```

## Cómo ejecutar

```bash
python 01_tracking.py
python 04_analysis_combined.py
python 05_animacion.py
python 06_sidebyside.py
```