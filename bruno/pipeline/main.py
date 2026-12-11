# main.py
import os
import numpy as np
import pydicom

from etapa1_opuestos import etapa1
from etapa2_segmentacion import etapa2
from etapa3_registro_productos import etapa3
from etapa4_fusion import etapa4

# --- Entradas (hardcodeadas) ---
CARPETA_DICOM = "data/Escaneo 22-7/Superficial"   # contiene 001.dcm ... 006.dcm
OUT_BASE = "bruno/volumenes/superficial_22_7"
ETAPAS = [1, 2, 3, 4]    # etapas a correr
FIXEDS = None            # ej. ["006"] para restringir etapas 3 y 4; None = los 6

CFG = {
    # Etapa 1
    "spacing": [0.156661, 0.156661, 0.813],
    "crop": [115, 690, 400, 620],     # fila_min, fila_max, col_min, col_max
    "mask_y": [50, 480],
    "percentiles": [1.0, 99.0],
    # Etapa 2
    "filas_cero": [[0, 60], [440, 575]],
    "frames_cero": 24,
    "percentil_seg": 95,
    "sigma_px": 1.5,
    # Etapa 3
    "icp_umbral_seg": 0.5,
    "icp_max_dist_mm": 30,
    "icp_n_max": 200000,
    "bs_grilla_mm": ["10", "10", "20"],
    "bs_schedule_grilla": ["4", "2", "2"],
    "bs_peso_penal": "0",
    "bs_peso_propiedad": "20",
    "bs_peso_ortonorm": "1",
    "bs_peso_lineal": "100",
    "bs_iteraciones": "40",
    # Etapa 4
    "margen_mm": 5,
}
# -------------------------------

IDS = [f"{i:03d}" for i in range(1, 7)]
# Nombres de carpeta de los 6 productos: 001_004, 002_005, ..., 006_003
PARES = [f"{IDS[i]}_{IDS[(i + 3) % 6]}" for i in range(6)]


def cargar_dicom(path):
    # (Z, Y, X) float32, un solo canal
    return pydicom.dcmread(path).pixel_array[..., 0].astype(np.float32)


if __name__ == "__main__":
    os.makedirs(OUT_BASE, exist_ok=True)

    if 1 in ETAPAS:  # los DICOM solo se cargan si hace falta la etapa 1
        vols = {i: cargar_dicom(os.path.join(CARPETA_DICOM, f"{i}.dcm")) for i in IDS}
        etapa1(vols, OUT_BASE, CFG)
        del vols
    if 2 in ETAPAS:
        etapa2(PARES, OUT_BASE, CFG)
    if 3 in ETAPAS:
        etapa3(PARES, OUT_BASE, CFG, FIXEDS)
    if 4 in ETAPAS:
        etapa4(PARES, OUT_BASE, CFG, FIXEDS)
    print("Listo")