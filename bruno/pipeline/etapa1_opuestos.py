# etapa1_opuestos.py
import os
import numpy as np
import itk


def recortar(vol, cfg):
    f0, f1, c0, c1 = cfg["crop"]
    # Filas de sobra al final: (profundidad - distancia entre paredes) / spacing_Y
    sobra = max(0, round((cfg["profundidad_cm"] - cfg["distancia_paredes_cm"]) * 10 / cfg["spacing"][1]))
    return vol[:, f0:f1 - sobra, c0:c1]


def a_itk(vol, spacing):
    img = itk.image_from_array(np.ascontiguousarray(vol, dtype=np.float32))
    img.SetSpacing(spacing)
    return img


def normalizar(vol, valido, p_bajo, p_alto):
    # Normaliza a [0,1] con percentiles de la región válida
    lo, hi = np.percentile(vol[valido], [p_bajo, p_alto])
    out = np.clip((vol - lo) / (hi - lo), 0.0, 1.0)
    out[~valido] = 0.0
    return out.astype(np.float32)


def parametros_elastix():
    po = itk.ParameterObject.New()
    # Rígido
    p = po.GetDefaultParameterMap("rigid")
    p["Metric"] = ["AdvancedNormalizedCorrelation"]
    p["AutomaticTransformInitialization"] = ["true"]
    p["AutomaticTransformInitializationMethod"] = ["GeometricalCenter"]
    p["AutomaticScalesEstimation"] = ["true"]
    p["NumberOfResolutions"] = ["3"]
    p["ImagePyramidSchedule"] = ["8", "8", "1", "4", "4", "1", "2", "2", "1"]
    p["MaximumNumberOfIterations"] = ["500"]
    p["NumberOfSpatialSamples"] = ["200000"]
    p["ResultImagePixelType"] = ["float"]
    po.AddParameterMap(p)
    # B-spline
    pb = po.GetDefaultParameterMap("bspline")
    pb["Registration"] = ["MultiMetricMultiResolutionRegistration"]
    pb["Metric"] = ["AdvancedNormalizedCorrelation", "TransformRigidityPenalty"]
    pb["Metric0Weight"] = ["1.0"]
    pb["Metric1Weight"] = ["1.0"]
    pb["LinearityConditionWeight"] = ["100.0"]
    pb["OrthonormalityConditionWeight"] = ["1.0"]
    pb["PropernessConditionWeight"] = ["2.0"]
    pb["FinalGridSpacingInPhysicalUnits"] = ["20", "20", "40"]
    pb["NumberOfResolutions"] = ["3"]
    pb["GridSpacingSchedule"] = ["4.0", "2.0", "1.0"]
    pb["ImagePyramidSchedule"] = ["8", "8", "1", "4", "4", "1", "2", "2", "1"]
    pb["MaximumNumberOfIterations"] = ["100"]
    pb["NumberOfSpatialSamples"] = ["200000"]
    pb["ImageSampler"] = ["Full"]
    pb["RequiredRatioOfValidSamples"] = ["0.1"]
    pb["ResultImagePixelType"] = ["float"]
    po.AddParameterMap(pb)
    return po


def registrar_par(vol_f, vol_m, id_f, id_m, out_base, cfg):

    print(f"--Registrando opuestos {id_f}_{id_m}")

    """Registra m (flip 180°) contra f y guarda el producto en disco."""
    out = os.path.join(out_base, "etapa1", f"{id_f}_{id_m}")
    #if os.path.exists(os.path.join(out, "producto.nii.gz")):  # salta si ya existe
    #    return
    os.makedirs(out, exist_ok=True)

    spacing = tuple(cfg["spacing"])  # (x, y, z)

    # Recorte y flip 180° del móvil, luego igualar frames
    fixed_np = recortar(vol_f, cfg)
    moving_np = recortar(vol_m, cfg)[:, ::-1, ::-1]
    n = min(fixed_np.shape[0], moving_np.shape[0])
    fixed_np, moving_np = fixed_np[-n:], moving_np[-n:]

    fixed, moving = a_itk(fixed_np, spacing), a_itk(moving_np, spacing)

    # Máscara fija (banda en Y)
    y0, y1 = cfg["mask_y"]
    mask_np = np.zeros(fixed_np.shape, dtype=np.uint8)
    mask_np[:, y0:y1, :] = 1
    mask = itk.image_from_array(mask_np)
    mask.CopyInformation(fixed)

    

    # Registro rígido + B-spline
    resultado, params = itk.elastix_registration_method(
        fixed, moving, parameter_object=parametros_elastix(),
        fixed_mask=mask, log_to_console=True)
    res_np = itk.array_from_image(resultado)
    print(f"{id_f}_{id_m} MSE antes/después: "
          f"{np.mean((fixed_np - moving_np)**2):.4f} / {np.mean((fixed_np - res_np)**2):.4f}")

    # Guardado del registro
    itk.imwrite(resultado, os.path.join(out, "moving_registrado_bspline.nii.gz"))
    itk.imwrite(fixed, os.path.join(out, "fixed.nii.gz"))
    itk.imwrite(moving, os.path.join(out, "moving_original.nii.gz"))
    for i, nombre in enumerate(["rigid", "bspline"]):
        po_i = itk.ParameterObject.New()
        po_i.AddParameterMap(params.GetParameterMap(i))
        po_i.WriteParameterFile(os.path.join(out, f"transform_params_{nombre}.txt"))

    # Máscara de validez: unos transformados con la misma cadena
    unos = itk.image_from_array(np.ones(moving_np.shape, np.float32))
    unos.CopyInformation(moving)
    pv = itk.ParameterObject.New()
    for i in range(2):
        pv.AddParameterMap(params.GetParameterMap(i))
    pv.SetParameter("FinalBSplineInterpolationOrder", "0")
    pv.SetParameter("DefaultPixelValue", "0")
    valido = itk.array_from_image(itk.transformix_filter(unos, pv, log_to_console=False)) > 0.5

    # Producto de los volúmenes normalizados
    A = normalizar(fixed_np, valido, *cfg["percentiles"])
    B = normalizar(res_np, valido, *cfg["percentiles"])
    P = (A * B).astype(np.float32)

    print("------------Listo!")

    for arr, nombre in [(P, "producto"), (valido.astype(np.uint8), "mascara_validez")]:
        img = itk.image_from_array(arr)
        img.CopyInformation(fixed)
        itk.imwrite(img, os.path.join(out, f"{nombre}.nii.gz"))



def etapa1(vols, out_base, cfg):

    print("INICIO ETAPA 1")

    """vols: dict {'001': array (Z,Y,X), ...}. Registra los 6 pares opuestos y guarda en disco."""
    ids = sorted(vols)
    for i, id_f in enumerate(ids):
        id_m = ids[(i + 3) % 6]  # cara opuesta
        registrar_par(vols[id_f], vols[id_m], id_f, id_m, out_base, cfg)

    #registrar_par(vols[ids[0]], vols[ids[0]], ids[0], ids[1], out_base, cfg)

    print("FIN ETAPA 1")