# Asistente AR de conducción (práctica IPM)

Unas gafas de realidad aumentada que **ven la carretera** (imagen o vídeo), **escuchan la pregunta** del conductor y **responden por voz**, anotando lo que ve.

| # | Funcionalidad | Preguntas de ejemplo |
|---|---|---|
| 1 | **Señales + razonamiento** (+ clasificador entrenado en GTSRB + líneas continuas/discontinuas) | «¿Qué significa esa señal?», «¿Puedo adelantar?», «¿Puedo aparcar aquí?», «¿Tengo prioridad?», «¿Puedo entrar por esta calle?», «¿A qué velocidad puedo ir?» |
| 2 | **Resaltado de vehículos y peatones + distancia aproximada** (en vídeo, aviso de los que se acercan) | «Resalta los coches», «¿A qué distancia está el coche de delante?», «¿Hay alguien cerca?» |
| 3 | **Cualquier objeto y escena** (generalización: funciona también fuera de la carretera) | «¿Hay algún peatón?», «Márcame la papelera», «¿Cuántas personas hay?», «¿Qué ves?» |
| 4 | **Detector de somnolencia** (vídeo): avisa si el conductor da una cabezada | «Avísame si me duermo». En los vídeos se vigila siempre, se pregunte lo que se pregunte |

## Pipeline

```
audio ─Whisper─> texto ─router (reglas / zero-shot)─> intención
                                                        │
          ┌─────────────────────────────────────────────┴──────────────────────────┐
  Funcionalidad 1                                                       Funcionalidad 2
  YOLO-World ("traffic sign") → detectar señales                 YOLO-seg → vehículos + máscaras
  ResNet18-GTSRB (nuestra) / CLIP → clasificar                   distancia: pinhole o Depth Anything V2
  OpenCV Canny+Hough → línea continua / discontinua              resaltado: fondo gris, color por distancia
  base de conocimiento + reglas → respuesta                      vídeo: ByteTrack → ¿se acerca?
          └─────────────────────────────────────────────┬──────────────────────────┘
                                   imagen/vídeo anotado + respuesta ─TTS─> voz

  Funcionalidad 3                                                       Funcionalidad 4 (vídeo)
  objeto es -> en (diccionario / MarianMT)                       correlación de fase entre frames
  YOLO-World con ese objeto → marcar / contar                    → inclinación de la mirada (grados)
  BLIP → descripción en inglés → MarianMT → español              bajada brusca y mantenida = cabezada → aviso
```

## Estructura

```
asistente-ar/
├── pyproject.toml            # dependencias (uv) con PyTorch + CUDA
├── app.py                    # interfaz Gradio para la demo (imagen y vídeo, micrófono)
├── notebooks/
│   └── practica.ipynb        # NOTEBOOK DE ENTREGA (explicación + demos + evaluación)
├── src/asistente/
│   ├── config.py             # TODOS los modelos, umbrales y rutas en un sitio
│   ├── asr.py                # Whisper
│   ├── intencion.py          # router de intenciones (reglas + zero-shot opcional)
│   ├── tts.py                # gTTS (online) / MMS-TTS (offline)
│   ├── traduccion.py         # es <-> en (diccionario + MarianMT) para YOLO-World y BLIP
│   ├── pipeline.py           # clase Asistente: imagen + voz -> imagen anotada + voz
│   ├── video.py              # procesado de vídeo (muestreo, tracking, mezcla de audio)
│   ├── vision/
│   │   ├── senales.py        # F1: YOLO-World + ResNet-GTSRB + CLIP
│   │   ├── clasificador_gtsrb.py  # modelo y transforms compartidos (entreno = inferencia)
│   │   ├── lineas.py         # F1: líneas continuas/discontinuas (OpenCV)
│   │   ├── vehiculos.py      # F2: detección (vehículos y peatones), distancia y resaltado
│   │   ├── general.py        # F3: buscar/contar cualquier objeto (YOLO-World) y describir (BLIP)
│   │   ├── somnolencia.py    # F4: cabezadas a partir del movimiento de la cámara
│   │   └── dibujo.py         # textos con tildes, cajas, banner tipo HUD
│   └── conocimiento/
│       ├── senales.py        # 43 clases GTSRB + extras de aparcamiento: qué permite/prohíbe cada una
│       └── razonamiento.py   # reglas que combinan señales + líneas + vehículos -> respuesta
├── scripts/
│   ├── entrenar_gtsrb.py     # entrenamiento (plus) + métricas y gráficas para la memoria
│   ├── generar_audios.py     # audios de las preguntas del banco de pruebas (gTTS)
│   └── evaluar.py            # ejecuta el banco de pruebas: intención, respuesta, WER, tiempos
├── data/ejemplos/
│   ├── casos.csv             # banco de pruebas (imagen/vídeo, pregunta, resultado esperado)
│   ├── imagenes/  videos/  audios/
├── models/                   # pesos entrenados (gtsrb_resnet18.pt) + métricas
├── outputs/                  # resultados generados
└── tests/                    # pytest: líneas (carreteras sintéticas), intención, razonamiento, cabezadas (vídeo sintético)
```

## Puesta en marcha (WSL / Ubuntu)

```bash
sudo apt update && sudo apt install -y ffmpeg
cd ~/asistente-ar
uv sync
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
uv run pytest                     # tests rápidos, sin GPU ni modelos
```

Si `torch.cuda.is_available()` da `False`: actualizad el driver de NVIDIA **en Windows** (los paquetes son CUDA 13.2). No instaléis drivers dentro de WSL.

## Orden de trabajo

1. **Entrenar el clasificador** (unos minutos en la 4070): `uv run scripts/entrenar_gtsrb.py`
   → `models/gtsrb_resnet18.pt` + `gtsrb_metricas.json`, `gtsrb_curvas.png`, `gtsrb_confusion.png`.
   Mientras no exista, las señales se clasifican solo con CLIP (sirve de *baseline* para comparar).
2. **Reunir ejemplos** en `data/ejemplos/imagenes` y `videos` con los nombres de `casos.csv` (o cambiad el CSV). Fotos propias, Mapillary, vídeos de dashcam, BDD100K… Incluid noche, lluvia, ciudad y carretera (generalización).
3. **Audios**: `uv run scripts/generar_audios.py` y grabad también algunos con vuestra voz.
4. **Demo**: `uv run app.py` → http://localhost:7860 (en WSL se abre desde el navegador de Windows, que se encarga del micrófono).
5. **Evaluar**: `uv run scripts/evaluar.py` (o `--texto` para saltar Whisper) → `outputs/evaluacion.csv`.
6. **Notebook**: `notebooks/practica.ipynb` (VS Code con el kernel `.venv`). También está preparado para Colab.

También se puede usar desde Python:

```python
from asistente.pipeline import Asistente
a = Asistente()
r = a.procesar("data/ejemplos/imagenes/stop.jpg", audio="data/ejemplos/audios/c02.mp3")
print(r.resumen())                       # transcripción, intención, respuesta, tiempos
r = a.procesar("foto.jpg", texto="¿Puedo adelantar?")   # sin audio, para probar
rv = a.procesar_video("dashcam.mp4", texto="Resalta los coches")
```

## Decisiones técnicas (para la memoria y la defensa)

- **Router con reglas + zero-shot**: las reglas son deterministas y explicables; el zero-shot NLI (`CONFIG.usar_zero_shot`) cubre frases no previstas.
- **YOLO-World** en lugar de YOLO normal para las señales: COCO solo tiene `stop sign`, mientras que un detector de vocabulario abierto encuentra cualquier señal a partir del texto.
- **ResNet18 + fine-tuning en GTSRB**: *transfer learning* desde ImageNet. Data augmentation **sin volteo horizontal** (voltear cambia el significado: curva izquierda ↔ derecha). El test oficial es la métrica fiable; la validación aleatoria es optimista porque GTSRB tiene secuencias de la misma señal.
- **CLIP zero-shot** para las señales que GTSRB no tiene (aparcamiento, R-307/R-308) y como plan B cuando la ResNet duda.
- **Líneas con visión clásica**: sin datos etiquetados, explicable y rápido. Se mide la fracción pintada y el número de trozos a lo largo de la recta ajustada. En vídeo se usa voto por mayoría entre frames.
- **Distancia pinhole con la ALTURA** de la caja (`d = H·f/h`): no depende de si el coche se ve de frente o de lado. Se compara con Depth Anything V2 métrico. Limitaciones: FOV supuesto y vehículos cortados por el borde.
- **Vídeo**: se analizan 5 fps (no 30) y a 960 px como máximo; ByteTrack mantiene los IDs y, si la distancia de un vehículo baja más de 1,5 m/s, se genera un aviso.
- **Generalización (F3)**: el enunciado pide que funcione con cualquier objeto y escena. Reutilizamos **YOLO-World** (ya cargado para las señales) con el objeto que diga el usuario, así no hace falta otro detector. Como los modelos trabajan en inglés, el objeto se traduce: primero un diccionario (rápido y sin sorpresas) y, si no está, **MarianMT**. «¿Qué ves?» usa **BLIP** para describir y MarianMT para pasarlo al español.
- **Somnolencia (F4)**: las gafas van en la cabeza, así que una cabezada hace que la cámara apunte de golpe hacia abajo y la escena **suba** en la imagen. Unas gafas reales usarían su giroscopio; aquí lo medimos con **correlación de fase** (`cv2.phaseCorrelate`) entre frames seguidos, que da el desplazamiento vertical global. Se acumula, se pasa a grados con la focal y se compara con la mirada normal (media móvil de 4 s). Solo es cabezada si la mirada baja **más de 15°**, **en menos de 1 s** y se queda abajo **0,5 s**: una cuesta o mirar abajo despacio no cuentan. Varias cabezadas en un minuto dan un aviso más fuerte. Se vigila en **todos** los vídeos y los avisos se dicen en el segundo exacto en que ocurren. Limitaciones: mirar el salpicadero de golpe también avisa (y no está mal) y con frames sin textura (de noche) la medida es menos fiable.
- **Diseño centrado en la persona**: resaltado de alto contraste (fondo atenuado, colores semáforo) y respuestas que **informan pero no deciden** («compruébalo tú»).

## Ajustes rápidos (`src/asistente/config.py`)

`whisper_modelo` (small/medium/turbo) · `tts_motor` (gtts/mms) · `metodo_distancia` (pinhole/depth) · `fov_horizontal_grados` · umbrales de distancia · `video_fps_proceso` · `conf_min_gtsrb` · `conf_general` · `cabezada_umbral_grados`, `cabezada_t_min`, `cabezada_t_bajada_max`.
Los parámetros de la zona de la calzada para las líneas están arriba del todo en `vision/lineas.py` (`ROI_*`): ajustadlos a vuestra cámara.
