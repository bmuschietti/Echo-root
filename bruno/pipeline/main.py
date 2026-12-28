# main.py
import os
import numpy as np
import pydicom
import time

from etapa1_opuestos import etapa1
from etapa2_segmentacion import etapa2
from etapa3_registro_productos import etapa3
from etapa4_fusion import etapa4

# --- Entradas (hardcodeadas) ---
CARPETA_DICOM = "bruno/volumenes/escaneos_11_12/superficial_03"   # contiene 001.dcm ... 006.dcm
OUT_BASE = "bruno/volumenes/escaneos_11_12/superficial_03/reconstruccion"
ETAPAS = [2,3,4]    # etapas a correr
FIXEDS = ["003"]            # ej. ["006"] para restringir etapas 3 y 4; None = los 6
RENOMBRAR = True

CFG = {
    # Etapa 1
    #"spacing": [0.156661, 0.156661, 0.813],  ahora se calcula del dicom
    "crop": [115, 690, 400, 620],     # fila_min, fila_max, col_min, col_max
    "mask_y": [50, 420],
    "percentiles": [1.0, 99.0],
    # Etapa 2
    "filas_cero": [[0, 50], [445, 460]],
    "frames_cero": 0,
    "percentil_seg": 95,  
    "sigma_px": 0,
    # Etapa 3
    "icp_umbral_seg": 0.5,
    "icp_max_dist_mm": 20,
    "icp_n_max": 200000,
    "bs_grilla_mm": ["10", "10", "20"],
    "bs_schedule_grilla": ["4", "2", "2"],
    "bs_peso_penal": "0",
    "bs_peso_propiedad": "20",
    "bs_peso_ortonorm": "1",
    "bs_peso_lineal": "10",
    "bs_iteraciones": "80",
    # Etapa 4
    "margen_mm": 5,
    #extra
    "vel_z": 15.5,                 # mm/s, velocidad del carro
    "profundidad_cm": 7,           # a mano, el DICOM no la guarda
    "distancia_paredes_cm": 7,
}
# -------------------------------


def leer_spacing(ruta, vel_z=15.5):
    # Devuelve (x, y, z) en mm
    d = pydicom.dcmread(ruta, stop_before_pixels=True)
    r = d.SequenceOfUltrasoundRegions[0]
    ft = np.array(d.FrameTimeVector, float)
    ft = ft[ft > 0]                              # sin el primer 0
    return (r.PhysicalDeltaX * 10,               # cm -> mm
            r.PhysicalDeltaY * 10,
            vel_z * ft.mean() / 1000)            # mm/s * s

def fmt(s):
    h, r = divmod(int(s), 3600)
    m, s = divmod(r, 60)
    return f"{h}h {m}m {s}s"

IDS = [f"{i:03d}" for i in range(1, 7)]
# Nombres de carpeta de los 6 productos: 001_004, 002_005, ..., 006_003
PARES = [f"{IDS[i]}_{IDS[(i + 3) % 6]}" for i in range(6)]

def rename_dicom_files_sequentially(dicom_folder):
    """
    Rename DICOM files in a folder sequentially based on their acquisition time.

    Args:
        dicom_folder (str): Path to the folder containing DICOM files.
    """

    print(f"Renaming files in {dicom_folder} based on acquisition time...")

    dicom_files = [f for f in os.listdir(dicom_folder) if f.endswith(".dcm")]

    # Extract acquisition time and associate with filename
    file_times = []
    for f in dicom_files:
        ds = pydicom.dcmread(os.path.join(dicom_folder, f), stop_before_pixels=True)
        time = ds.get("AcquisitionTime", "000000")
        file_times.append((f, time))

    # Sort by time
    file_times.sort(key=lambda x: x[1])

    # Rename or number sequentially
    for idx, (f, t) in enumerate(file_times, 1):
        old_path = os.path.join(dicom_folder, f)
        new_filename = f"{idx:03d}.dcm"  
        new_path = os.path.join(dicom_folder, new_filename)
        os.rename(old_path, new_path)
        print(f"{f} -> {new_filename}")


def cargar_dicom(path):
    # (Z, Y, X) float32, un solo canal
    return pydicom.dcmread(path).pixel_array[..., 0].astype(np.float32)


if __name__ == "__main__":
    os.makedirs(OUT_BASE, exist_ok=True)

    if RENOMBRAR:
        rename_dicom_files_sequentially(CARPETA_DICOM)    
    if 1 in ETAPAS:  # los DICOM solo se cargan si hace falta la etapa 1
        t0 = time.perf_counter()
        CFG["spacing"] = list(leer_spacing(os.path.join(CARPETA_DICOM, "001.dcm"), CFG["vel_z"]))
        print("Spacing (x, y, z) mm:", CFG["spacing"])
        vols = {i: cargar_dicom(os.path.join(CARPETA_DICOM, f"{i}.dcm")) for i in IDS}
        etapa1(vols, OUT_BASE, CFG)
        del vols
        tiempos = time.perf_counter() - t0
        print(f"tardó {fmt(tiempos)}")
    if 2 in ETAPAS:
        t0 = time.perf_counter()
        etapa2(PARES, OUT_BASE, CFG)
        tiempos = time.perf_counter() - t0
        print(f"tardó {fmt(tiempos)}")
    if 3 in ETAPAS:
        t0 = time.perf_counter()
        etapa3(PARES, OUT_BASE, CFG, FIXEDS)
        tiempos = time.perf_counter() - t0
        print(f"tardó {fmt(tiempos)}")
    if 4 in ETAPAS:
        t0 = time.perf_counter()
        etapa4(PARES, OUT_BASE, CFG, FIXEDS)
        tiempos = time.perf_counter() - t0
        print(f"tardó {fmt(tiempos)}")
    print("Listo")