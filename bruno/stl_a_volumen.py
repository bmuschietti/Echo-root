import numpy as np
import cv2
import vtk
import itk
import pydicom
from vtk.util import numpy_support

# --- Parámetros ---
RUTA_STL = "bruno/volumenes/escaneos_11_12/fantoma2_cut.stl"
ruta_escaneo = "bruno/volumenes/escaneos_11_12/superficial_02/001.dcm"
GRILLA_ESCANEO = (568, 568, 195)           # (x, y, z) vóxeles del recorte
FLIP_Z = False                             # True si la tapa quedó abajo respecto del escaneo
#RUTA_COMPLETO = "bruno/volumenes/escaneos_11_12/superficial_02/stl_volumen_completo.nii.gz"
RUTA_EN_GRILLA = "bruno/volumenes/escaneos_11_12/superficial_02/stl_grilla_escaneo.nii.gz"

CARA_STL = 6    # cara en cuya pose está el STL
CARA_SUMA = 3   # cara fixed de la suma

def leer_spacing(ruta, vel_z=15.5):
    # Devuelve (x, y, z) en mm
    d = pydicom.dcmread(ruta, stop_before_pixels=True)
    r = d.SequenceOfUltrasoundRegions[0]
    ft = np.array(d.FrameTimeVector, float)
    ft = ft[ft > 0]                              # sin el primer 0
    return (r.PhysicalDeltaX * 10,               # cm -> mm
            r.PhysicalDeltaY * 10,
            vel_z * ft.mean() / 1000)            # mm/s * s

SPACING = list(leer_spacing(ruta_escaneo, vel_z=15.5))

# --- Leer STL ---
reader = vtk.vtkSTLReader()
reader.SetFileName(RUTA_STL)
reader.Update()
poly = reader.GetOutput()
b = poly.GetBounds()

# --- Grilla que cubre todo el STL con el spacing del escaneo ---
dims = [int(np.ceil((b[2 * i + 1] - b[2 * i]) / SPACING[i])) + 1 for i in range(3)]
img = vtk.vtkImageData()
img.SetSpacing(SPACING)
img.SetDimensions(dims)
img.SetOrigin(b[0], b[2], b[4])
img.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 1)
img.GetPointData().GetScalars().Fill(1)

# --- Voxelizar (interior = 1) ---
p2s = vtk.vtkPolyDataToImageStencil()
p2s.SetInputData(poly)
p2s.SetOutputOrigin(img.GetOrigin())
p2s.SetOutputSpacing(img.GetSpacing())
p2s.SetOutputWholeExtent(img.GetExtent())
p2s.Update()

st = vtk.vtkImageStencil()
st.SetInputData(img)
st.SetStencilConnection(p2s.GetOutputPort())
st.ReverseStencilOff()
st.SetBackgroundValue(0)
st.Update()

arr = numpy_support.vtk_to_numpy(st.GetOutput().GetPointData().GetScalars())
arr = arr.reshape(dims[2], dims[1], dims[0]).astype(np.uint8)   # (z, y, x)
if FLIP_Z:
    arr = arr[::-1]
print("Volumen STL (z, y, x):", arr.shape, "| vóxeles = 1:", int(arr.sum()))


RUTA_SUMA =  "bruno/volumenes/escaneos_11_12/superficial_02/reconstruccion/002_005/suma.nii.gz"

ref = itk.imread(RUTA_SUMA, itk.F)
shape_ref = itk.array_from_image(ref).shape        # (z, y, x)

out = np.zeros(shape_ref, dtype=np.uint8)

print("Extensión STL (mm):", [round(b[2*i+1] - b[2*i], 1) for i in range(3)])  # x, y, z
print("arr (z,y,x):", arr.shape, "| suma (z,y,x):", shape_ref)
print("Spacing usado (x,y,z):", SPACING)

# Z: alineado al último frame (techo). XY: centrado.
nz_s, ny_s, nx_s = shape_ref
nz_a, ny_a, nx_a = arr.shape

nz = min(nz_a, nz_s)
ny = min(ny_a, ny_s)
nx = min(nx_a, nx_s)

# Z: se conservan los últimos frames del STL y se ponen al final de la suma
sz_src = slice(nz_a - nz, nz_a)
sz_dst = slice(nz_s - nz, nz_s)
# XY: centrado
sy_src = slice((ny_a - ny) // 2, (ny_a - ny) // 2 + ny)
sy_dst = slice((ny_s - ny) // 2, (ny_s - ny) // 2 + ny)
sx_src = slice((nx_a - nx) // 2, (nx_a - nx) // 2 + nx)
sx_dst = slice((nx_s - nx) // 2, (nx_s - nx) // 2 + nx)

out[sz_dst, sy_dst, sx_dst] = arr[sz_src, sy_src, sx_src]

# Ángulo horario fixed (suma) -> moving (STL), en (-180, 180]
ang = ((CARA_STL - CARA_SUMA) * 60 + 180) % 360 - 180
ang = 180 if ang == -180 else ang

# Misma matriz 2D que usa el pipeline, sobre el centro de la grilla
h, w = out.shape[1:]
M = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), -ang, 1.0)

# Se rota cada frame (vecino más cercano para conservar el 0/1)
for z in range(out.shape[0]):
    out[z] = cv2.warpAffine(out[z], M, (w, h), flags=cv2.INTER_NEAREST)
print(f"STL rotado {ang}° (cara {CARA_STL} -> {CARA_SUMA})")

vol = itk.image_from_array(out)
vol.CopyInformation(ref)                            # origen, spacing y dirección de la suma
itk.imwrite(vol, RUTA_EN_GRILLA)


