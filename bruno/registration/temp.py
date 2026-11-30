import itk
for nombre, ruta in [("atlas", "bruno/volumenes/superficial/6fixed/suma_6fixed.nii.gz"), ("escaneo 1", "bruno/volumenes/superficial/vol_1.nii.gz")]:
    img = itk.imread(ruta, itk.F)
    print(nombre, "| shape (z,y,x):", itk.array_from_image(img).shape,
          "| spacing:", tuple(img.GetSpacing()), "| origin:", tuple(img.GetOrigin()))