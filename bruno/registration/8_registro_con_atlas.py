import itk
import numpy as np
import cv2
import os

# --- Entradas ---
ATLAS = "bruno/volumenes/superficial/6fixed/suma_6fixed.nii.gz"
DICOMS = [("bruno/volumenes/superficial/vol_1.nii.gz", 60, "1"),     # (volumen recortado, ángulo horario desde la cara del fixed del atlas, nro)
          ("bruno/volumenes/superficial/vol_2.nii.gz", 120, "2"),
          ("bruno/volumenes/superficial/vol_3.nii.gz", 180, "3"),
          ("bruno/volumenes/superficial/vol_4.nii.gz", -120, "4"),
          ("bruno/volumenes/superficial/vol_5.nii.gz", -60, "5"),
          ("bruno/volumenes/superficial/vol_6.nii.gz", 0, "6")]
OUT = "bruno/volumenes/superficial/registro_con_atlas"

# --- Parámetros ---
ITER_RIGIDO, ITER_BSPLINE = "500", "500"
GRILLA_MM, SCHEDULE_GRILLA = ["10", "10", "20"], ["4", "2", "1"]
PESO_PENAL, PESO_PROPIEDAD, PESO_ORTONORM, PESO_LINEAL = "1", "20", "1", "100"
# -----------------------------
os.makedirs(OUT, exist_ok=True)

atlas = itk.imread(ATLAS, itk.F)
atlas_np = itk.array_from_image(atlas)                      # (z, y, x)
_, ny, nx = atlas_np.shape
sp, org = np.array(itk.spacing(atlas)), np.array(itk.origin(atlas))
assert np.allclose(itk.array_from_matrix(atlas.GetDirection()), np.eye(3)), "Se asumió dirección identidad"

def normalizar(a, m=None):
    # Normalización por percentiles p1-p99 (sobre la región válida)
    lo, hi = np.percentile(a[m] if m is not None else a, [1, 99])
    return np.clip((a - lo) / (hi - lo + 1e-8), 0, 1).astype(np.float32)

def guardar_rotacion(Rinv, c, nz, ruta):
    # Rotación inicial alrededor del centro del recorte: AffineTransform fixed(mm) -> moving(mm)
    A = np.eye(3); A[:2, :2] = Rinv
    t = np.zeros(3); t[:2] = c - Rinv @ c
    params = " ".join(repr(float(v)) for v in list(A.flatten()) + list(t))
    with open(ruta, "w") as f:
        f.write(f'''(Transform "AffineTransform")
(NumberOfParameters 12)
(TransformParameters {params})
(InitialTransformParameterFileName "NoInitialTransform")
(HowToCombineTransforms "Compose")
(FixedImageDimension 3)
(MovingImageDimension 3)
(FixedInternalImagePixelType "float")
(MovingInternalImagePixelType "float")
(Size {nx} {ny} {nz})
(Index 0 0 0)
(Spacing {sp[0]} {sp[1]} {sp[2]})
(Origin {org[0]} {org[1]} {org[2]})
(Direction 1 0 0 0 1 0 0 0 1)
(UseDirectionCosines "true")
(CenterOfRotationPoint 0 0 0)
(ResampleInterpolator "FinalBSplineInterpolator")
(FinalBSplineInterpolationOrder 1)
(Resampler "DefaultResampler")
(DefaultPixelValue 0)
(ResultImageFormat "nii")
(ResultImagePixelType "float")
''')

def escribir_mapa(mapa, ruta):
    po = itk.ParameterObject.New(); po.AddParameterMap(mapa); po.WriteParameterFile(ruta)

for ruta, ang, nro in DICOMS:
    print(f"Escaneo {nro} ({ang}°)")
    mov0 = itk.imread(ruta, itk.F)
    mov_np = itk.array_from_image(mov0)
    n = min(atlas_np.shape[0], mov_np.shape[0])             # mismo criterio de frames
    fix_np, mov_np = atlas_np[-n:], mov_np[-n:]
    nz, h, w = mov_np.shape
    msp, morg = np.array(itk.spacing(mov0)), np.array(itk.origin(mov0))

    # Centro del recorte (mm); debe coincidir con el centro de la grilla del atlas
    c = morg[:2] + np.array([(w - 1) / 2, (h - 1) / 2]) * msp[:2]
    c_atlas = org[:2] + np.array([(nx - 1) / 2, (ny - 1) / 2]) * sp[:2]
    assert np.allclose(c, c_atlas, atol=sp[0]), f"Centros distintos: {c} vs {c_atlas}"

    # Rotación inicial (misma convención cv2 que el resto del pipeline)
    R = cv2.getRotationMatrix2D((0, 0), -ang, 1.0)[:, :2]
    Rinv = np.linalg.inv(R)
    ruta_rot = os.path.join(OUT, f"dicom{nro}_rotacion_inicial.txt")
    guardar_rotacion(Rinv, c, nz, ruta_rot)

    # Máscara: región del atlas cubierta por el escaneo rotado
    xs, ys = np.meshgrid(np.arange(nx), np.arange(ny))
    fx, fy = org[0] + xs * sp[0] - c[0], org[1] + ys * sp[1] - c[1]
    ix = (Rinv[0, 0] * fx + Rinv[0, 1] * fy + c[0] - morg[0]) / msp[0]
    iy = (Rinv[1, 0] * fx + Rinv[1, 1] * fy + c[1] - morg[1]) / msp[1]
    m2 = (ix >= -0.5) & (ix <= w - 0.5) & (iy >= 49.5) & (iy <= 479.5)   # filas útiles 50:480 del recorte
    m3 = np.broadcast_to(m2, (nz, ny, nx))

    fixed = itk.image_from_array(normalizar(fix_np, m3));  fixed.CopyInformation(atlas)
    moving = itk.image_from_array(normalizar(mov_np));     
    moving.SetSpacing(mov0.GetSpacing())
    moving.SetOrigin(mov0.GetOrigin())
    moving.SetDirection(atlas.GetDirection())   # identidad, igual que el atlas
    mask = itk.image_from_array(m3.astype(np.uint8).copy()); mask.CopyInformation(atlas)

    # Rígido + B-spline encadenados
    pm = itk.ParameterObject.New()
    p = pm.GetDefaultParameterMap("rigid")
    p["Metric"] = ["AdvancedMeanSquares"]
    p["AutomaticTransformInitialization"] = ["false"]
    p["AutomaticScalesEstimation"] = ["true"]
    p["NumberOfResolutions"] = ["3"]
    p["ImagePyramidSchedule"] = ["8", "8", "1", "4", "4", "1", "2", "2", "1"]
    p["MaximumNumberOfIterations"] = [ITER_RIGIDO]
    p["NumberOfSpatialSamples"] = ["200000"]
    p["DefaultPixelValue"] = ["0"]
    p["ErodeMask"] = ["false"]
    p["ImageSampler"] = ["RandomSparseMask"]
    pm.AddParameterMap(p)

    bs = pm.GetDefaultParameterMap("bspline", 3)
    bs["AutomaticTransformInitialization"] = ["false"]
    bs["NumberOfResolutions"] = ["3"]
    bs["ImagePyramidSchedule"] = ["8", "8", "1", "4", "4", "1", "2", "2", "1"]
    bs["FinalGridSpacingInPhysicalUnits"] = GRILLA_MM
    bs["GridSpacingSchedule"] = SCHEDULE_GRILLA
    bs["MaximumNumberOfIterations"] = [ITER_BSPLINE]
    bs["DefaultPixelValue"] = ["0"]
    bs["ErodeMask"] = ["false"]
    bs["NumberOfSpatialSamples"] = ["200000"]
    bs["Registration"] = ["MultiMetricMultiResolutionRegistration"]
    bs["Metric"] = ["AdvancedMeanSquares", "TransformRigidityPenalty"]
    bs["Metric0Weight"] = ["1.0"]
    bs["Metric1Weight"] = [PESO_PENAL]
    #bs["PropernessConditionWeight"] = [PESO_PROPIEDAD]
    #bs["OrthonormalityConditionWeight"] = [PESO_ORTONORM]
    #bs["LinearityConditionWeight"] = [PESO_LINEAL]
    pm.AddParameterMap(bs)

    for nombre, im in [("fixed", fixed), ("moving", moving)]:
        print(nombre, "| size:", tuple(im.GetLargestPossibleRegion().GetSize()),
            "| origin:", tuple(im.GetOrigin()), "| spacing:", tuple(im.GetSpacing()),
            "| direction:", [round(v, 3) for v in itk.array_from_matrix(im.GetDirection()).flatten()])

    reg, tp = itk.elastix_registration_method(
        fixed, moving, parameter_object=pm, fixed_mask=mask,
        initial_transform_parameter_file_name=ruta_rot, log_to_console=True)

    # Guardar volumen y transformaciones (rotación -> rígido -> B-spline)
    itk.imwrite(reg, os.path.join(OUT, f"dicom{nro}_registrado.nii.gz"))
    ruta_rig = os.path.join(OUT, f"dicom{nro}_transform_rigido.txt")
    escribir_mapa(tp.GetParameterMap(0), ruta_rig)
    mb = tp.GetParameterMap(1)
    mb["InitialTransformParameterFileName"] = [ruta_rig]
    escribir_mapa(mb, os.path.join(OUT, f"dicom{nro}_transform_bspline.txt"))

print("Listo")