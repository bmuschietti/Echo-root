# etapa3_icp.py
import os
import numpy as np
import itk
import cv2
import open3d as o3d


def cargar_par(ruta_f, ruta_m):
    # Carga e iguala frames con [-n:]
    ref = itk.imread(ruta_f, itk.F)
    f = itk.array_from_image(ref)
    m = itk.array_from_image(itk.imread(ruta_m, itk.F))
    n = min(f.shape[0], m.shape[0])
    return ref, f[-n:], m[-n:]


def banda_coincidencia(M, h, w):
    # Región del fixed cubierta por el moving rotado
    Minv = np.linalg.inv(np.vstack([M, [0, 0, 1]]))
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    mx = Minv[0, 0] * xs + Minv[0, 1] * ys + Minv[0, 2]
    my = Minv[1, 0] * xs + Minv[1, 1] * ys + Minv[1, 2]
    return (mx >= -0.5) & (mx <= w - 0.5) & (my >= -0.5) & (my <= h - 0.5)


def angulo(id_f, id_m):
    # Ángulo horario fixed -> moving, en (-180, 180]
    a = ((int(id_m) - int(id_f)) * 60 + 180) % 360 - 180
    return 180 if a == -180 else a


def icp(ref, fixed_np, moving_np, ang, ruta_txt, cfg, rng, id_f, id_m):
    nz, h, w = fixed_np.shape
    sp, org = np.array(itk.spacing(ref)), np.array(itk.origin(ref))
    D = itk.array_from_matrix(ref.GetDirection())
    n_max = cfg["icp_n_max"]

    M = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), -ang, 1.0)

    if abs(int(id_f) - int(id_m)) == 3: #volumenes opuestos quitamos los bordes
        y0, y1 = cfg["mask_y"]
        banda = np.zeros((h, w), dtype=bool)
        banda[max(0, y0):min(h, y1), :] = True
    else:
        banda = banda_coincidencia(M, h, w)

    def a_mm(x, y, z):
        idx = np.stack([x, y, z], axis=1).astype(np.float64)
        return org + (D @ (idx * sp).T).T

    def submuestrear(p):
        return p[rng.choice(len(p), n_max, replace=False)] if len(p) > n_max else p

    # Nube del fixed (dentro de la banda)
    zf, yf, xf = np.nonzero(fixed_np > cfg["icp_umbral_seg"])
    d = banda[yf, xf]
    P_fixed = submuestrear(a_mm(xf[d], yf[d], zf[d]))

# Nube del moving con la rotación inicial aplicada
    zm, ym, xm = np.nonzero(moving_np > cfg["icp_umbral_seg"])
    xr = M[0, 0] * xm + M[0, 1] * ym + M[0, 2]
    yr = M[1, 0] * xm + M[1, 1] * ym + M[1, 2]
    d = (xr >= -0.5) & (xr <= w - 0.5) & (yr >= -0.5) & (yr <= h - 0.5)
    if abs(int(id_f) - int(id_m)) == 3:
        d &= (yr >= y0) & (yr < y1)
    P_moving = submuestrear(a_mm(xr[d], yr[d], zm[d]))

    # ICP rígido
    src = o3d.geometry.PointCloud(); src.points = o3d.utility.Vector3dVector(P_moving)
    tgt = o3d.geometry.PointCloud(); tgt.points = o3d.utility.Vector3dVector(P_fixed)
    res = o3d.pipelines.registration.registration_icp(
        src, tgt, cfg["icp_max_dist_mm"], np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=500))
    T = res.transformation
    print(f"  ICP fitness {res.fitness:.3f} | rmse {res.inlier_rmse:.3f} mm")

    # Transformación total (rotación + ICP) como AffineTransform de elastix
    G = np.eye(4); G[:3, :3] = D @ np.diag(sp); G[:3, 3] = org
    Mi = np.eye(4); Mi[:2, :2] = M[:, :2]; Mi[:2, 3] = M[:, 2]
    F = np.linalg.inv(G @ Mi @ np.linalg.inv(G)) @ np.linalg.inv(T)
    params = " ".join(repr(float(v)) for v in list(F[:3, :3].flatten()) + list(F[:3, 3]))
    dir_str = " ".join(repr(float(v)) for v in D.flatten())
    with open(ruta_txt, "w") as f:
        f.write(f'''(Transform "AffineTransform")
(NumberOfParameters 12)
(TransformParameters {params})
(InitialTransformParameterFileName "NoInitialTransform")
(HowToCombineTransforms "Compose")
(FixedImageDimension 3)
(MovingImageDimension 3)
(FixedInternalImagePixelType "float")
(MovingInternalImagePixelType "float")
(Size {w} {h} {nz})
(Index 0 0 0)
(Spacing {sp[0]} {sp[1]} {sp[2]})
(Origin {org[0]} {org[1]} {org[2]})
(Direction {dir_str})
(UseDirectionCosines "true")
(CenterOfRotationPoint 0 0 0)
(ResampleInterpolator "FinalBSplineInterpolator")
(FinalBSplineInterpolationOrder 1)
(Resampler "DefaultResampler")
(DefaultPixelValue 0)
(ResultImageFormat "nii")
(ResultImagePixelType "float")
''')


def bspline(ref, fixed_np, moving_np, ang, ruta_icp, ruta_vol, ruta_txt, cfg, id_f, id_m):
    nz, h, w = fixed_np.shape
    fixed = itk.image_from_array(fixed_np.astype(np.float32));   fixed.CopyInformation(ref)
    moving = itk.image_from_array(moving_np.astype(np.float32)); moving.CopyInformation(ref)

    # Máscara de coincidencia (misma banda que el ICP)
    M = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), -ang, 1.0)
    if abs(int(id_f) - int(id_m)) == 3:
        y0, y1 = cfg["mask_y"]
        m2 = np.zeros((h, w), dtype=np.uint8)
        m2[max(0, y0):min(h, y1), :] = 1
    else:
        m2 = banda_coincidencia(M, h, w).astype(np.uint8)
    mask = itk.image_from_array(np.broadcast_to(m2, (nz, h, w)).copy())
    mask.CopyInformation(ref)

    pm = itk.ParameterObject.New()
    bs = pm.GetDefaultParameterMap("bspline", 3)
    bs["AutomaticTransformInitialization"] = ["false"]
    bs["NumberOfResolutions"] = ["3"]
    bs["ImagePyramidSchedule"] = ["8", "8", "1", "4", "4", "1", "2", "2", "1"]
    bs["FinalGridSpacingInPhysicalUnits"] = cfg["bs_grilla_mm"]
    bs["GridSpacingSchedule"] = cfg["bs_schedule_grilla"]
    bs["MaximumNumberOfIterations"] = [cfg["bs_iteraciones"]]
    bs["DefaultPixelValue"] = ["0"]
    bs["ErodeMask"] = ["false"]
    bs["ImageSampler"] = ["Full"]
    bs["Registration"] = ["MultiMetricMultiResolutionRegistration"]
    bs["Metric"] = ["AdvancedNormalizedCorrelation", "TransformRigidityPenalty"]
    bs["Metric0Weight"] = ["1.0"]
    bs["Metric1Weight"] = [cfg["bs_peso_penal"]]
    bs["PropernessConditionWeight"] = [cfg["bs_peso_propiedad"]]
    bs["OrthonormalityConditionWeight"] = [cfg["bs_peso_ortonorm"]]
    bs["LinearityConditionWeight"] = [cfg["bs_peso_lineal"]]
    pm.AddParameterMap(bs)

    resultado, params = itk.elastix_registration_method(
        fixed, moving, parameter_object=pm, fixed_mask=mask,
        initial_transform_parameter_file_name=ruta_icp, log_to_console=False)

    itk.imwrite(resultado, ruta_vol)
    po = itk.ParameterObject.New()
    po.AddParameterMap(params.GetParameterMap(0))
    po.WriteParameterFile(ruta_txt)


def etapa3(pares, out_base, cfg, fixeds=None):

    print("INICIO ETAPA 3: registro de productos")

    """Para cada producto como fixed, registra (ICP + B-spline) los otros 5.
    pares: ['001_004', ...]. fixeds: ids a usar como fixed (default: todos)."""
    rng = np.random.default_rng(0)
    ids = {p[:3]: p for p in pares}
    for id_f in (fixeds or sorted(ids)):

        print(f"---Registrando al fixed {id_f}")

        out = os.path.join(out_base, "etapa3", ids[id_f])
        os.makedirs(out, exist_ok=True)
        e2_f = os.path.join(out_base, "etapa2", ids[id_f])
        for id_m in sorted(ids):

            print(f"-----Moving {id_m}")

            if id_m == id_f:
                continue
            ruta_icp = os.path.join(out, f"moving{id_m}_transform_icp.txt")
            ruta_vol = os.path.join(out, f"moving{id_m}_registrado.nii.gz")
            ruta_bs = os.path.join(out, f"moving{id_m}_transform_bspline.txt")
            #if os.path.exists(ruta_bs):  # salta si ya existe (es lo último que se escribe)
            #    continue
            ang = angulo(id_f, id_m)
            e2_m = os.path.join(out_base, "etapa2", ids[id_m])
            print(f"Fixed {id_f} | moving {id_m} ({ang}°)")

            # 1) ICP sobre los _seg
            ref, f_seg, m_seg = cargar_par(os.path.join(e2_f, "producto_seg.nii.gz"),
                                           os.path.join(e2_m, "producto_seg.nii.gz"))
            icp(ref, f_seg, m_seg, ang, ruta_icp, cfg, rng, id_f, id_m)

            # 2) B-spline sobre los _limpio, partiendo del ICP
            ref, f_lim, m_lim = cargar_par(os.path.join(e2_f, "producto_limpio.nii.gz"),
                                           os.path.join(e2_m, "producto_limpio.nii.gz"))
            bspline(ref, f_lim, m_lim, ang, ruta_icp, ruta_vol, ruta_bs, cfg, id_f, id_m)

        print("---Listo!")

    print("FIN ETAPA 3")