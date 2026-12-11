# Echo Root: trabajo base y pipeline de reconstrucción

## 1. Trabajo base

**Contexto.** Investigación de doctorado en ciencia de datos. Sistema Echo Root: máquina que adquiere ultrasonido de raíces dentro de una maceta y genera un `.dcm` (DICOM) por escaneo.

**Idea general.** 6 escaneos por planta (rotaciones de 60°), fusionados en un único volumen. Problema central: reconstrucción de volumen 3d, reverberación y ruido que afectan el análisis.

**Maceta.** Prisma hexagonal, lado 41 mm, altura interior 253 mm, pared 3 mm, esquinas R7. La tapa con las raíces es una pieza separada.

**Estructuras en las imágenes.**
1. Bordes de la maceta: bandas intensas arriba y abajo.
2. Raíces: elipses en corte transversal, con colas de reverberación hacia la pared opuesta.
3. Reverberaciones locales: líneas horizontales brillantes aproximadamente periódicas en profundidad.

**Modelo vigente.** Raíces finas impresas 3D con ground truth.

**Datos de los DICOM (Philips Lumify, transductor L12-4U).**

| | Superficial | Vascular | Ocular |
|---|---|---|---|
| Processing Function | SMPARTS_SUPERF | VASC_CAROTID | OCULAR |
| Frames | 188 | 188–190 | 196 |
| mm/frame en Z | ≈ 0.813 |  |  |

- Shape `(frames, 768, 1024, 3)`; los 3 canales son idénticos (se usa uno).
- Spacing XY: 0.156661 mm/píxel (`PhysicalDeltaX/Y` = 0.0156661 cm). El tag `PixelSpacing = 15.6661` no se usa.
- Spacing Z = velocidad del carro (15.5 mm/s) × frame time medio (de `Frame Time Vector`, sin el primer 0). Recorrido ≈ 165 mm.
- El DICOM no guarda frecuencia, profundidad ni ganancia. Trabajo hecho con **Superficial**; falta replicar con **Vascular**.
- Recorte (Superficial): filas 115–690, columnas 400–620 (220 × 575 px ≈ 34.5 × 90.1 mm). El centro de la imagen recortada se toma como centro de rotación (aproximado).

**Criterio de frames.** Si dos volúmenes difieren en frames, se descartan los primeros del más largo (`[-n:]`), igual en todas las etapas.

## 2. Pipeline

### Etapa 1. Pares opuestos (0°–180°)
Pares 1–4, 2–5, 3–6, 4-1, 5,2, 6,3 (cada uno cubre el mismo espacio físico).
1. Recortar ambos volúmenes con los mismos índices y **luego** hacer flip 180° del móvil.
2. Registro con itk-elastix: rígido (EulerTransform, `AdvancedMeanSquares`, pirámide 8-4-2 sin submuestrear Z) y B-spline encadenado (MSE + penalización, grilla 10×10×20 mm), con máscara fija en el fixed para reducir la influencia de los bordes.
3. Producto vóxel a vóxel de los dos volúmenes normalizados por percentiles (p1–p99, sobre la región válida). Actúa como AND: conserva lo brillante en ambos (raíces) y atenúa la reverberación, que no coincide entre caras.

Resultado: 6 productos separados entre sí por 60°.

### Etapa 2. Limpieza y segmentación
Por producto:
1. Poner en 0 las filas de las paredes (ej. `(0,60)` y `(440,575)`), sin recortar el array para conservar tamaño y centro.
2. Umbral por percentil (p95 de los vóxeles > 0).
3. Suavizado gaussiano en XY (σ ≈ 1.5 px).
Salidas: `_limpio` (intensidades) y `_seg` (segmentación suavizada).

### Etapa 3. ICP sobre la segmentación
Se toma uno de los productos como fixed y se le registran por ICP los otros 5.
- Nubes de puntos: vóxeles `_seg` > 0.5 en mm, submuestreo a 200 000 puntos.
- Rotación inicial: se considera desde el fixed hacia el moving en sentido horario (del 1-4 al 2-5 es +60 grados) (misma matriz de `cv2` usada en 2D) y máscara de coincidencia: región del fixed cubierta por el moving rotado (banda inclinada, igual en todos los frames).
- ICP rígido, `MAX_DIST_MM = 30`, 500 iteraciones.
- Se guarda el volumen registrado y la transformación total (rotación + ICP) como `AffineTransform` de elastix, un archivo por par.

### Etapa 4. Registro elástico sobre los volúmenes
- Fixed y moving: los `_limpio`. Transformación inicial: la del ICP.
- B-spline con `AdvancedMeanSquares`, máscara de coincidencia y `ImageSampler = Full`.
- Configuración final: grilla 10×10×20 mm, `Metric1Weight = 0`. Con peso ≥ 10 el optimizador casi no se movía.
- Con peso 0 el alineamiento fue bueno y sin estiramiento visible, pero los `TransformParameters` mostraron nodos con desplazamientos de hasta ~17 mm. Conviene medir el determinante del Jacobiano y el tamaño de las raíces antes de darlo por definitivo.

### Etapa 5. Fusión
- Grilla grande (≈ 680 × 681 × 187 px, mismo spacing) que contiene cualquier giro del recorte.
- El fixed se coloca sin transformar; cada moving se remuestrea **una sola vez** desde su original con la cadena completa (ICP + B-spline) vía `transformix`.
- Suma directa o promedio.
- Se repite tomando cada uno de los 6 volúmenes como fixed, obteniendo 6 sumas.

### Etapa 6. Rotación y promedio de las sumas
Las 6 sumas quedan en la pose de su fixed. 

###Etapa 7. pendiente
Elegir una de las 6 sumas como fixed y registrale las otras. Obtencion de "atlas" (sigue estando sesgado a un fixed, no hay forma de sortearlo)

## 3. Problemas abiertos

1. **Promedio no alineado.** Tras rotar, cada estructura aparece duplicada y levemente desplazada (unos píxeles, uniforme). Hipótesis: cada suma tiene su origen en el centro aproximado de su recorte, y ese centro no coincide con el eje real de la maceta. Propuesta: estimar la traslación XY residual entre sumas (correlación de fase) y corregirla antes de promediar.
2. **STL como verdad de referencia.** Contiene solo raíces (recortado, malla posiblemente abierta pero voxeliza bien). Pendiente: alinearlo a la suma (centro XY, ángulo de la cara 2, pegado al último frame en Z).
3. **Replicar con Vascular.** Cambia el spacing Z (≈ 1.307 mm) y hay que revisar recorte, filas de paredes y percentil de segmentación.
4. 
5. **Automatización.** Unificar los scripts en un proceso único con archivo de configuración por preset, una carpeta por par y etapas que se salten si ya existe la salida.

## 4. Notas técnicas

- `WriteParameterFile` acepta un solo mapa: escribir cada mapa por separado y revisar `InitialTransformParameterFileName` (debe apuntar a un archivo existente; el nombre del ICP debe ser distinto por par).
- `transformix_filter(..., log_to_console=True)` muestra la causa real de los errores internos.
- Visualización: ITK-SNAP con el fixed como imagen principal y los demás como capas.


## Instrucciones
necesito que me des respuestas cortas y concisas, profesionales, porque sos una herramienta para este proyecto. no quiero que te pongas a armar código o scripts sin que te lo pida yo explícitamente. lo mismo con ideas, avanzamos según yo digo y quiera. cualquier cosa que no sepas o recuerdes o info que te falte me preguntas, no quiero que asumas datos que no conoces. el código lo voy a querer en lo posible simplificado y con unos poco comentarios cortos que expliquen los pasos

