# Asistente AR de conducción (práctica IPM)

Unas gafas de realidad aumentada que **ven la carretera** (imagen o vídeo), **escuchan la pregunta** del conductor y **responden por voz**, anotando lo que ve.

| # | Funcionalidad | Preguntas de ejemplo |
|---|---|---|
| 1 | **Señales + razonamiento** (+ clasificador entrenado en GTSRB + líneas continuas/discontinuas) | «¿Qué significa esa señal?», «¿Puedo adelantar?», «¿Puedo aparcar aquí?», «¿Tengo prioridad?», «¿Puedo entrar por esta calle?», «¿A qué velocidad puedo ir?» |
| 2 | **Resaltado de vehículos + distancia aproximada** (en vídeo, aviso de los que se acercan) | «Resalta los coches», «¿A qué distancia está el coche de delante?», «¿Hay algún coche cerca?» |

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
│   ├── pipeline.py           # clase Asistente: imagen + voz -> imagen anotada + voz
│   ├── video.py              # procesado de vídeo (muestreo, tracking, mezcla de audio)
│   ├── vision/
│   │   ├── senales.py        # F1: YOLO-World + ResNet-GTSRB + CLIP
│   │   ├── clasificador_gtsrb.py  # modelo y transforms compartidos (entreno = inferencia)
│   │   ├── lineas.py         # F1: líneas continuas/discontinuas (OpenCV)
│   │   ├── vehiculos.py      # F2: detección, distancia y resaltado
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
└── tests/                    # pytest: líneas (carreteras sintéticas), intención, razonamiento
```

## Puesta en marcha (WSL / Ubuntu)

```bash
sudo apt update && sudo apt install -y ffmpeg
cd ~/asistente-ar
uv sync
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
uv run pytest                     # 35 tests rápidos, sin GPU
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
- **Validación cruzada ResNet ↔ CLIP por familia de señal** (forma + color): si la ResNet dice "ciclistas" (triángulo rojo) pero CLIP ve un rectángulo azul, se corrige o se descarta. Las señales informativas azules (radar, etc.) no están en GTSRB: se reconocen como tales y el asistente dice que no sabe interpretarlas.
- **Semáforos**: YOLO-World los detecta ("traffic light") y el color se lee con HSV.
- **Depuración**: `uv run scripts/depurar_senales.py foto.jpg` explica caja por caja qué decidió cada modelo y por qué.
- **Filtros contra falsos positivos**: se descartan las cajas muy anchas (paneles de dirección), lo que CLIP reconoce como "no es una señal" (paneles, peajes, carteles) y las clasificaciones con confianza < 40 %.
- **OCR del número en las señales de velocidad** (EasyOCR): GTSRB no tiene 40, 90 ni 110 km/h, así que un 40 se clasificaba como 60. Ahora la red dice *que es* un límite y el OCR dice *cuál*.
- **CLIP zero-shot** para las señales que GTSRB no tiene (aparcamiento, R-307/R-308) y como plan B cuando la ResNet duda.
- **Segmentación de la calzada (SegFormer, Cityscapes)** antes de buscar líneas: en fotos desde dentro del coche, el volante, las manos o un reflejo del sol se tomaban por una línea. Ahora la pintura solo se busca sobre la carretera y la recta solo se mide donde pasa por ella.
- **Tipo de vehículo** (`CONFIG.tipo_vehiculo`): hay señales que solo afectan a camiones (prohibido adelantar a camiones, prohibido camiones). Con un turismo el asistente las menciona como aviso; con un camión, prohíben.
- **Líneas con visión clásica**: sin datos etiquetados, explicable y rápido. Se mide la fracción pintada y el número de trozos a lo largo de la recta ajustada. En vídeo se usa voto por mayoría entre frames.
- **Distancia pinhole con la ALTURA** de la caja (`d = H·f/h`): no depende de si el coche se ve de frente o de lado. Se compara con Depth Anything V2 métrico. Limitaciones: FOV supuesto y vehículos cortados por el borde.
- **Vídeo**: se analizan 5 fps (no 30) y a 960 px como máximo; ByteTrack mantiene los IDs y, si la distancia de un vehículo baja más de 1,5 m/s, se genera un aviso.
- **Diseño centrado en la persona**: resaltado de alto contraste (fondo atenuado, colores semáforo) y respuestas que **informan pero no deciden** («compruébalo tú»).

## Ajustes rápidos (`src/asistente/config.py`)

`whisper_modelo` (small/medium/turbo) · `tts_motor` (gtts/mms) · `metodo_distancia` (pinhole/depth) · `fov_horizontal_grados` · umbrales de distancia · `video_fps_proceso` · `conf_min_gtsrb`.
Los parámetros de la zona de la calzada para las líneas están arriba del todo en `vision/lineas.py` (`ROI_*`): ajustadlos a vuestra cámara.
