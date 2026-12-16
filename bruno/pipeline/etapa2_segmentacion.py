# etapa2_segmentacion.py
import os
import numpy as np
import itk
from scipy.ndimage import gaussian_filter


def guardar(arr, ref, ruta):
    img = itk.image_from_array(arr.astype(np.float32))
    img.CopyInformation(ref)
    itk.imwrite(img, ruta)


def segmentar_producto(par, out_base, cfg):

    print(f"--Segmentando y limpinado producto_{par}")

    """Lee el producto de etapa1, limpia, segmenta y guarda en etapa2."""
    out = os.path.join(out_base, "etapa2", par)
    ruta_seg = os.path.join(out, "producto_seg.nii.gz")
    # if os.path.exists(ruta_seg):  # salta si ya existe
    #     return
    os.makedirs(out, exist_ok=True)

    ref = itk.imread(os.path.join(out_base, "etapa1", par, "producto.nii.gz"), itk.F)
    vol = itk.array_from_image(ref).astype(np.float32)  # (z, y, x)

    # Paredes en 0 (se conserva tamaño y centro)
    for a, b in cfg["filas_cero"]:
        vol[:, a:b, :] = 0
    # Frames iniciales sin raíces en 0
    vol[:cfg["frames_cero"]] = 0

    # Umbral por percentil sobre vóxeles > 0
    umbral = np.percentile(vol[vol > 0], cfg["percentil_seg"])
    seg = (vol > umbral).astype(np.float32)
    print(f"{par} umbral p{cfg['percentil_seg']} = {umbral:.4f} | vóxeles: {int(seg.sum())}")

    # Suavizado gaussiano solo en XY
    if cfg["sigma_px"] > 0:
        seg = gaussian_filter(seg, sigma=(0, cfg["sigma_px"], cfg["sigma_px"]))

    guardar(vol, ref, os.path.join(out, "producto_limpio.nii.gz"))
    guardar(seg, ref, ruta_seg)  # la segmentación va al final: marca etapa completa

    print("----------Listo!")


def etapa2(pares, out_base, cfg):

    print("INICIO ETAPA 2")

    """pares: lista de nombres de carpeta, ej. ['001_004', ...]."""
    for par in pares:
        segmentar_producto(par, out_base, cfg)

    print("FIN ETAPA 2")