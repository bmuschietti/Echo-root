import numpy as np
import pydicom
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

# --- Parámetros ---
RUTA = "bruno/volumenes/escaneos_11_12/superficial_01/001.dcm"
FRAME = 80
CROP = [115, 690, 400, 620]   # fila_min, fila_max, col_min, col_max
SIGMA = 3     
profundidad = 10
distancia_paredes_cm = 8                # suavizado del perfil (px)
# ------------------

# Carga un canal y recorta
vol = pydicom.dcmread(RUTA).pixel_array[..., 0].astype(np.float32)
f0, f1, c0, c1 = CROP
sobra = max(0, round((profundidad - distancia_paredes_cm) * 10 / 0.174))
print(sobra, f1-sobra)
frame = vol[FRAME, f0:(f1-sobra), c0:c1]

# Perfil: promedio de cada fila sobre X, y versión suavizada
perfil = frame.mean(axis=1)
suave = gaussian_filter1d(perfil, SIGMA)

# --- Filtro de bordes por umbral ---
UMBRAL = 40   # intensidad media; elegilo mirando el perfil

# Desde cada extremo, avanzar mientras el perfil suavizado supere el umbral
n = len(suave)
i0 = 0
while i0 < n and suave[i0] > UMBRAL:
    i0 += 1
i1 = n
while i1 > 0 and suave[i1 - 1] > UMBRAL:
    i1 -= 1
print(f"Se anulan filas [0, {i0}) y [{i1}, {n})")

# Mismo frame con los intervalos en 0
filtrado = frame.copy()
filtrado[:i0] = 0
filtrado[i1:] = 0
y = np.arange(len(suave))


import cv2

# --- Hough: solo cálculo ---
IMG = filtrado                      # o `filtrado`
CANNY_BAJO, CANNY_ALTO = 50, 150
UMBRAL_VOTOS, LARGO_MIN, HUECO_MAX = 30, 50, 10
TOL_ANGULO = 5

img8 = cv2.normalize(IMG, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
img8 = cv2.GaussianBlur(img8, (5, 5), 0)
bordes = cv2.Canny(img8, CANNY_BAJO, CANNY_ALTO)
lineas = cv2.HoughLinesP(bordes, 1, np.pi / 180, UMBRAL_VOTOS,
                         minLineLength=LARGO_MIN, maxLineGap=HUECO_MAX)
horiz = []
if lineas is not None:
    for x1, y1, x2, y2 in lineas.reshape(-1, 4):
        ang = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(ang) < TOL_ANGULO or abs(abs(ang) - 180) < TOL_ANGULO:
            horiz.append((x1, y1, x2, y2))
filas_hough = sorted({(l[1] + l[3]) // 2 for l in horiz})
print(f"Segmentos horizontales: {len(horiz)} | filas Y: {filas_hough}")

# --- Figura única ---
y = np.arange(len(suave))
fig, ax = plt.subplots(1, 3, figsize=(13, 6), gridspec_kw={"width_ratios": [1, 1, 2]})

ax[0].imshow(frame, cmap="gray", aspect="auto", vmin=0, vmax=frame.max())
ax[0].set_title("Original")

ax[1].imshow(filtrado, cmap="gray", aspect="auto", vmin=0, vmax=frame.max())
# for x1, y1, x2, y2 in horiz:                      # segmentos de Hough
#     ax[1].plot([x1, x2], [y1, y2], color="cyan", lw=1)
ax[1].set_xlim(0, filtrado.shape[1]); ax[1].set_ylim(filtrado.shape[0], 0)
ax[1].set_title("Filtrado + Hough")

ax[2].plot(suave, y, color="red")
ax[2].axvline(UMBRAL, color="blue", ls="--", label="umbral")
ax[2].axhline(i0, color="green", ls=":")
ax[2].axhline(i1, color="green", ls=":", label="límites umbral")
for k, f in enumerate(filas_hough):               # filas de Hough
    ax[2].axhline(f, color="orange", lw=0.8, alpha=0.7,
                  label="filas Hough" if k == 0 else None)
ax[2].invert_yaxis()
ax[2].legend()
ax[2].set_title("Perfil suavizado")
plt.tight_layout()
plt.show()