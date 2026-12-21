# etapa4_fusion.py
import os
import numpy as np
import itk


def fusionar(id_f, ids, out_base, cfg):

    print(f"---Fusionando al fixed_{id_f}")

    """Suma el fixed con los otros 5 productos remuestreados en una grilla grande."""
    out = os.path.join(out_base, "etapa4", ids[id_f])
    ruta_suma = os.path.join(out, "suma.nii.gz")
    # if os.path.exists(ruta_suma):  # salta si ya existe
    #     return
    os.makedirs(out, exist_ok=True)

    ref = itk.imread(os.path.join(out_base, "etapa2", ids[id_f], "producto_limpio.nii.gz"), itk.F)
    fixed_full = itk.array_from_image(ref)
    nz0, h, w = fixed_full.shape
    sp, org = np.array(itk.spacing(ref)), np.array(itk.origin(ref))
    D = itk.array_from_matrix(ref.GetDirection())

    # Grilla grande que contiene cualquier giro
    R = np.hypot(w * sp[0] / 2, h * sp[1] / 2) + cfg["margen_mm"]
    N = int(np.ceil(2 * R / sp[0]))
    px, py = int(np.ceil((N - w) / 2)), int(np.ceil((N - h) / 2))
    nx, ny = w + 2 * px, h + 2 * py
    org_big = org - D @ (sp * np.array([px, py, 0]))

    # Cada moving se remuestrea una sola vez con la cadena completa (ICP + B-spline)
    res = []
    for id_m in sorted(ids):
        if id_m == id_f:
            continue
        ruta_m = os.path.join(out_base, "etapa2", ids[id_m], "producto_limpio.nii.gz")
        mov_np = itk.array_from_image(itk.imread(ruta_m, itk.F))
        n = min(nz0, mov_np.shape[0])  # criterio de frames [-n:]
        mov = itk.image_from_array(mov_np[-n:].astype(np.float32))
        mov.CopyInformation(ref)

        po = itk.ParameterObject.New()
        po.AddParameterFile(os.path.join(out_base, "etapa3", ids[id_f],
                                         f"moving{id_m}_transform_bspline.txt"))
        po.SetParameter("Size", [str(nx), str(ny), str(n)])
        po.SetParameter("Origin", [repr(float(v)) for v in org_big])
        po.SetParameter("Spacing", [repr(float(v)) for v in sp])
        po.SetParameter("DefaultPixelValue", "0")
        po.SetParameter("FinalBSplineInterpolationOrder", "1")
        res.append(itk.array_from_image(itk.transformix_filter(mov, po)).astype(np.float32))
        print(f"Fixed {id_f} | moving {id_m} remuestreado")

    # Frames comunes (últimos nz) y suma directa
    nz = min([nz0] + [r.shape[0] for r in res])
    fixed_big = np.zeros((nz, ny, nx), np.float32)
    fixed_big[:, py:py + h, px:px + w] = fixed_full[-nz:]
    prom = (fixed_big + sum(r[-nz:] for r in res)) / 6

    img = itk.image_from_array(prom.astype(np.float32))
    img.SetSpacing(tuple(float(v) for v in sp))
    img.SetOrigin(tuple(float(v) for v in org_big))
    img.SetDirection(ref.GetDirection())
    itk.imwrite(img, ruta_suma)

    print("---Listo!")


def etapa4(pares, out_base, cfg, fixeds=None):

    print("INICIO ETAPA 4: fusión de productos")

    """pares: ['001_004', ...]. fixeds: ids a usar como fixed (default: todos)."""
    ids = {p[:3]: p for p in pares}
    for id_f in (fixeds or sorted(ids)):
        fusionar(id_f, ids, out_base, cfg)

    print("FIN ETAPA 4")