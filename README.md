# Asistente AR de conducción (práctica IPM)

Unas gafas de realidad aumentada que **ven la carretera** (imagen o vídeo), **escuchan la pregunta** del conductor y **responden por voz**, anotando lo que ve.

| # | Funcionalidad | Preguntas de ejemplo |
|---|---|---|
| 1 | **Lectura de la vía**: señales, semáforos y líneas, y qué te permiten hacer | «¿Qué significa esa señal?», «¿Puedo adelantar?», «¿Puedo aparcar aquí?», «¿Tengo prioridad?», «¿El semáforo está en verde?», «¿A qué velocidad puedo ir?» |
| 2 | **Riesgo de colisión**: profundidad de la escena, obstáculos en tu carril y tiempo hasta el choque | «¿Voy a chocar?», «¿Hay algo delante?», «¿A qué distancia está el coche de delante?», «Resalta los coches» |
| 3 | **Preguntas libres sobre cualquier escena** (generalización: también fuera de la carretera) | «¿Hay algún peatón?», «¿Cuántas personas hay?», «¿De qué color es el autobús?», «¿Es de noche?», «¿Qué ves?» |
| 4 | **Detector de somnolencia** (vídeo): avisa si el conductor da una cabezada | «Avísame si me duermo». En los vídeos se vigila siempre, se pregunte lo que se pregunte |

### Por qué son cuatro funcionalidades distintas

Cada una resuelve un tipo de problema diferente, con datos de entrada, modelos y salidas diferentes:

| | Tipo de problema | Qué mira | Modelos | Qué devuelve |
|---|---|---|---|---|
| **F1** | Reconocer y leer normas | Forma, color y texto de las señales; pintura de la calzada | ResNet18 **entrenada por nosotros** (GTSRB), **OCR** (EasyOCR), color HSV, **SegFormer** (segmentación por píxel) + OpenCV | Qué dice la señal y qué puedes hacer |
| **F2** | Geometría 3D y movimiento | Profundidad de cada píxel y cómo cambia en el tiempo | **Depth Anything V2** (profundidad métrica), geometría del suelo, **ByteTrack** | Metros al obstáculo, tiempo hasta el choque, mapa de profundidad |
| **F3** | Visión + lenguaje | La imagen junto con la frase del usuario | **Grounding DINO**, **BLIP-VQA**, BLIP, MarianMT | Lo que se pide marcado, contado o respondido |
| **F4** | Señal temporal | Movimiento global de la cámara frame a frame | **Correlación de fase** (procesado de señal, sin redes) | Aviso de cabezada |

## Pipeline

```
audio ─Whisper─> texto ─router (reglas / zero-shot)─> intención
                                                        │
          ┌─────────────────────────────────────────────┴──────────────────────────┐
  F1 · Lectura de la vía                                          F2 · Riesgo de colisión
  YOLO-World → candidatos a señal y semáforos                     Depth Anything V2 → metros de cada píxel
  ResNet18-GTSRB (nuestra) + CLIP (familia) → clase               suelo vs superficie vertical → obstáculos
  EasyOCR → número de los límites de velocidad                      en tu carril, sin saber qué son
  HSV → color del semáforo                                        YOLO-seg → les pone nombre (coche, peatón)
  SegFormer (calzada) + Canny/Hough → línea continua/discont.     vídeo: ByteTrack + TTC = distancia / velocidad
  reglas → «¿puedo...?»                                           → mapa de profundidad y «¡Frena!»
          └─────────────────────────────────────────────┬──────────────────────────┘
                                   imagen/vídeo anotado + respuesta ─TTS─> voz

  F3 · Preguntas libres                                           F4 · Somnolencia (vídeo)
  es -> en (diccionario / MarianMT)                               correlación de fase entre frames
  Grounding DINO (+ mosaico 2x2 al contar) → marcar / contar      → inclinación de la mirada (grados)
  BLIP-VQA → respuesta a cualquier pregunta                       bajada brusca y mantenida = cabezada
  BLIP → descripción → MarianMT → español
```

## Estructura

```
ipm_gafas/
├── pyproject.toml            # dependencias (pip o uv) con PyTorch + CUDA
├── app.py                    # interfaz Gradio para la demo (imagen y vídeo, micrófono)
├── notebooks/
│   └── practica.ipynb        # NOTEBOOK DE ENTREGA (explicación + demos + evaluación)
├── src/asistente/
│   ├── config.py             # TODOS los modelos, umbrales y rutas en un sitio
│   ├── cli.py / __main__.py  # línea de comandos: python -m asistente ...
│   ├── asr.py                # Whisper
│   ├── intencion.py          # router de intenciones (reglas + zero-shot opcional) -> funcionalidad
│   ├── tts.py                # gTTS (online) / MMS-TTS (offline)
│   ├── traduccion.py         # es <-> en (diccionario + MarianMT) para Grounding DINO, BLIP y BLIP-VQA
│   ├── herramientas.py       # localizar ffmpeg y decodificar audio
│   ├── pipeline.py           # clase Asistente: entiende la petición y la pasa a su funcionalidad
│   ├── video.py              # bucle de vídeo genérico (muestreo, monitores, mezcla de audio)
│   ├── analisis_cabezadas.py # gráfica + vídeo anotado de las cabezadas (para calibrar)
│   ├── funcionalidades/      # UNA CLASE POR FUNCIONALIDAD, misma interfaz
│   │   ├── __init__.py       # registro: clave -> clase (se cargan solo al usarlas)
│   │   ├── base.py           # Funcionalidad, ProcesadorVideo, Salida, Aviso
│   │   ├── senales.py        # F1
│   │   ├── riesgo.py         # F2
│   │   ├── general.py        # F3
│   │   └── somnolencia.py    # F4 (y monitor siempre activo en vídeo)
│   ├── vision/               # detectores de bajo nivel (no saben nada de preguntas)
│   │   ├── senales.py        # F1: YOLO-World + ResNet-GTSRB + CLIP + OCR + semáforos
│   │   ├── carretera.py      # F1: SegFormer, máscara de la calzada para las líneas
│   │   ├── clasificador_gtsrb.py  # modelo y transforms compartidos (entreno = inferencia)
│   │   ├── lineas.py         # F1: líneas continuas/discontinuas (OpenCV)
│   │   ├── riesgo.py         # F2: profundidad, obstáculos sin clase, tiempo hasta el choque
│   │   ├── vehiculos.py      # F2: vehículos y peatones con nombre (YOLO-seg), distancia y resaltado
│   │   ├── general.py        # F3: Grounding DINO (buscar/contar), BLIP-VQA (preguntas) y BLIP (describir)
│   │   ├── somnolencia.py    # F4: cabezadas a partir del movimiento de la cámara
│   │   └── dibujo.py         # textos con tildes, cajas, banner tipo HUD
│   └── conocimiento/
│       ├── senales.py        # 43 clases GTSRB + extras de aparcamiento: qué permite/prohíbe cada una
│       └── razonamiento.py   # reglas que combinan señales + líneas + vehículos -> respuesta
├── scripts/
│   ├── entrenar_gtsrb.py     # entrenamiento (plus) + métricas y gráficas para la memoria
│   ├── depurar_senales.py    # explica caja por caja qué decidió cada modelo de la F1
│   ├── generar_audios.py     # audios de las preguntas del banco de pruebas (gTTS)
│   └── evaluar.py            # ejecuta el banco de pruebas: intención, respuesta, WER, tiempos
├── data/ejemplos/
│   ├── casos.csv             # banco de pruebas (imagen/vídeo, pregunta, resultado esperado)
│   ├── imagenes/  videos/  audios/
├── models/                   # pesos entrenados (gtsrb_resnet18.pt) + métricas
├── outputs/                  # resultados generados
└── tests/                    # pytest: router, razonamiento, líneas, cabezadas y vídeo de punta a punta (sintéticos)
```

## Puesta en marcha

### Windows con conda (sin WSL)

```powershell
conda create -n ipm_gafas -c conda-forge --override-channels python=3.12 -y
conda activate ipm_gafas
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu132
pip install -e . pytest
python -m asistente diagnostico     # comprueba librerías, GPU y ffmpeg
pytest                              # tests rápidos, sin GPU ni modelos
```

ffmpeg no hace falta instalarlo aparte: si no está en el PATH se usa el que trae `imageio-ffmpeg`.
Si el índice `cu132` no tiene tu versión, probad `cu130` o `cu128`.

**Windows con Control inteligente de aplicaciones**: puede bloquear DLL sin firmar (`WinError 4551`, «Una directiva de Control de aplicaciones bloqueó este archivo»). Si pasa al importar PyTorch, suele bastar con volver a ejecutar. La DLL del paquete `kernels` (que trae transformers 5) está bloqueada siempre, así que el asistente desactiva `kernels` antes de cargar cualquier modelo (`herramientas.preparar_transformers`); no lo necesitamos.

### WSL / Ubuntu con uv

```bash
sudo apt update && sudo apt install -y ffmpeg
uv sync
uv run python -m asistente diagnostico
uv run pytest
```

Si `torch.cuda.is_available()` da `False`: actualizad el driver de NVIDIA **en Windows**. No instaléis drivers dentro de WSL.

### Probar desde la línea de comandos

```powershell
python -m asistente intencion "¿Puedo adelantar?" "Márcame la papelera"   # solo el router, instantáneo
python -m asistente imagen foto.jpg --texto "¿Hay algún peatón?" --abrir
python -m asistente imagen foto.jpg --audio pregunta.m4a --abrir
python -m asistente video viaje.mp4 --texto "Resalta los coches" --abrir
python -m asistente video viaje.mp4 --audio pregunta.mp3 --fps 10 --abrir  # más fluido (y más lento)
python -m asistente cabezadas cabezada.mp4 --abrir                       # gráfica + vídeo con el indicador
```

`cabezadas` solo usa OpenCV (no carga modelos) y acepta `--umbral`, `--t-min`, `--t-bajada` y `--fov` para calibrar.

## Cómo añadir una funcionalidad

El pipeline y el bucle de vídeo no conocen ninguna funcionalidad concreta: buscan en un registro la que corresponde a la intención.

1. `intencion.py`: nueva `Intencion`, su regla en `REGLAS` y su clave en `FUNCIONALIDAD`.
2. `funcionalidades/mi_funcionalidad.py`: una clase que herede de `Funcionalidad` con `imagen()` (responde sobre una foto) y `sesion_video()` (devuelve un `ProcesadorVideo` con `observar`, `anotar` y `respuesta`).
3. `funcionalidades/__init__.py`: una línea en `FUNCIONALIDADES` (y en `MONITORES` si debe vigilar todos los vídeos, como las cabezadas).

Las clases se importan solo al usarlas, así que una funcionalidad nueva no ralentiza el arranque ni carga modelos que no hacen falta.

## Orden de trabajo

(Con conda, los comandos son los mismos sin `uv run`.)

1. **Entrenar el clasificador** (unos 10 minutos con una RTX 4060): `uv run scripts/entrenar_gtsrb.py`
   → `models/gtsrb_resnet18.pt` + `gtsrb_metricas.json`, `gtsrb_curvas.png`, `gtsrb_confusion.png`.
   Mientras no exista, las señales se clasifican solo con CLIP.
   Después, `uv run scripts/comparar_clip_gtsrb.py` → `gtsrb_comparacion.json/.png` (CLIP zero-shot frente a la ResNet).
2. **Reunir ejemplos** en `data/ejemplos/imagenes` y `videos` con los nombres de `casos.csv` (o cambiad el CSV). Fotos propias, Mapillary, vídeos de dashcam, BDD100K… Incluid noche, lluvia, ciudad y carretera (generalización).
3. **Audios**: `uv run scripts/generar_audios.py` y grabad también algunos con vuestra voz.
4. **Demo**: `uv run app.py` → http://localhost:7860 (en WSL se abre desde el navegador de Windows, que se encarga del micrófono).
5. **Evaluar**: `uv run scripts/evaluar.py` (o `--texto` para saltar Whisper) → `outputs/evaluacion.csv`.
6. **Notebook**: `notebooks/practica.ipynb` (VS Code con el kernel `.venv`). En Colab (con GPU) se sube el zip de la entrega a `/content` y se ejecuta todo; sin zip, la primera celda clona la rama de la entrega y la sección 2.1 entrena la ResNet.

También se puede usar desde Python:

```python
from asistente.pipeline import Asistente
a = Asistente()
r = a.procesar("data/ejemplos/imagenes/stop.jpg", audio="data/ejemplos/audios/c02.mp3")
print(r.resumen())                       # transcripción, intención, respuesta, tiempos
r = a.procesar("foto.jpg", texto="¿Puedo adelantar?")   # sin audio, para probar
rv = a.procesar_video("dashcam.mp4", texto="Resalta los coches")
```

## Evaluación (`scripts/evaluar.py`)

Banco de 27 casos (`data/ejemplos/casos.csv`), con las cuatro funcionalidades: 12 fotos y 2 fragmentos de vídeo de Wikimedia Commons con licencia libre (créditos en `data/ejemplos/CREDITOS.md`), 2 vídeos propios para la somnolencia, un caso límite, reformulaciones que diría alguien en la demo («Dime cuántos coches hay», «¿Puedes contar las personas?», «¿Ves una bicicleta?»), casos de riesgo de colisión (c23-c25: cerca, acercándose en vídeo y despejado), preguntas libres (c26-c27) y la pregunta en audio (gTTS) de cada caso.

**Qué cuenta como respuesta correcta:** debe contener las palabras de `respuesta_contiene` y, si el caso tiene `valor_referencia`, el primer número que dice debe caer en ese rango. Hay referencias en los recuentos y las distancias:
- c20: 5 coches contados a mano, se acepta de 4 a 6;
- c21: 1 persona, exacto;
- c16: la plaza tiene unas 100 personas con las del fondo, se exige al menos 40;
- c09: de 5 a 10 m, estimado a mano porque la escena no está medida.

Antes bastaba con que apareciera «cuento» o «metros», así que «cuento 2» y «cuento 20» aprobaban igual.

| Métrica | Resultado |
|---|---|
| Intención detectada (Whisper + router) | 27/27 (100 %) |
| Respuesta correcta | 27/27 (100 %) |
| WER de Whisper (`small`) | 0 % (audios sintéticos: con voz real y ruido será peor) |
| Tiempo medio por caso | ~13 s en total (sobre todo la primera carga de cada modelo); ~2,5 s de visión y razonamiento (RTX 4060) |
| Tests unitarios (`pytest`) | 159 |

**Lo que se arregló gracias al banco:**
- **Horizonte bajo:** el cielo entraba en la zona de la calzada como «pintura». Ahora se descartan las manchas grandes que no son alargadas.
- **Varias líneas en un lado:** se mezclaban la línea central y la del borde. Ahora se usa RANSAC y se elige la recta del propio carril.
- **Avisos que se pisaban:** dos banners en el mismo frame se superponían. Ahora sale uno solo, el del vehículo más cercano, con «(y N más)».
- **Salpicadero:** en la dashcam de los vídeos, el salpicadero ocupaba la parte baja y el limpiaparabrisas parecía una línea. En vídeo se detecta con `DetectorCapo`, porque es la zona que no cambia entre frames, y se recorta.
- **c11, lluvia:** antes respondía «está permitido adelantar» por un único frame (de 60) en que la línea parecía discontinua. Ahora la respuesta de vídeo exige que la línea se haya clasificado en al menos la mitad de los frames y con un 75 % de acuerdo. Si no, dice que no la distingue con fiabilidad.
- **Multitudes y coches tapados:** YOLO-World a 640 px contaba 20 personas en la plaza y 3 de 5 coches (c20). Con Grounding DINO y el mosaico de 2x2 cuenta 40 personas y 4 coches.
- **Reformulaciones:** «¿Puedes contar las personas?», «Cuenta los coches», «¿Ves una bicicleta?» y «¿Ves algún perro?» salían como intención desconocida o equivocada. «Dime cuántos coches hay» buscaba el objeto «dime cuántos coches». Ahora tienen reglas y tests.

**Limitaciones que se ven en el banco:**
- **c19, señal descolorida:** ahora acierta porque CLIP la reconoce como «estacionamiento prohibido» antes de llegar a la ResNet. La ResNet sola sigue diciendo «paso obligatorio por la derecha» al 93 %: un clasificador de clases cerradas puede equivocarse con mucha seguridad ante algo que no ha visto así. El 98,9 % de GTSRB se mide con recortes limpios de señales conocidas.
- **Recuentos:** en multitudes se sigue contando por debajo (40 de unas 100 personas) y un coche muy tapado se pierde (4 de 5 en c20).
- **Riesgo:** el pasillo es fijo (recto delante); en una curva cerrada mira por donde no va el coche. Las distancias de Depth Anything no están calibradas con una escena medida.
- **Distancias:** no hay ninguna escena medida, así que la referencia de c09 es solo un rango plausible.
- **Coste:** CLIP descarta bien lo que no es carretera, pero es una red más en cada frame de vídeo.

## Decisiones técnicas (para la memoria y la defensa)

- **Router con reglas + zero-shot**: las reglas son deterministas y explicables; el zero-shot NLI (`CONFIG.usar_zero_shot`) cubre frases no previstas.
- **YOLO-World** en lugar de YOLO normal para las señales: COCO solo tiene `stop sign`, mientras que un detector de vocabulario abierto encuentra cualquier señal a partir del texto.
- **ResNet18 + fine-tuning en GTSRB**: *transfer learning* desde ImageNet. Data augmentation **sin volteo horizontal** (voltear cambia el significado: curva izquierda ↔ derecha). La validación separa **tracks enteras** (GTSRB guarda ~30 fotos seguidas de la misma señal física; si se separa por foto, val tiene casi las mismas imágenes que train y sale optimista).
  - **Resultado**: **98,9 %** en el test oficial (12.630 imágenes) tras 10 épocas (9,7 min en una RTX 4060), frente al **27,5 % de CLIP zero-shot** con los mismos prompts. La ResNet además es más rápida (~1-2 ms frente a ~3 ms por señal).
  - **Errores**: casi todos entre señales que se parecen de verdad: curva doble ↔ intersección con prioridad (triángulos con un símbolo pequeño) y fin de prohibición de adelantar ↔ prohibido adelantar (mismo dibujo con una barra gris). La peor clase es «curva doble» (F1 0,79).
  - **Umbral de confianza 0,8** (`conf_min_gtsrb`): en el test acepta el 97,8 % de las señales y acierta el 99,7 % de las aceptadas. Lo que la ResNet no conoce (una señal cortada por el borde, un cartel) se queda en ~0,6 y se descarta. Sin este umbral, una señal de «no aparcar» medio fuera de la foto salía como «120 km/h».
  - Se descartan también las cajas con forma imposible para una señal (más de el doble de ancha que alta o al revés).
- **OCR de velocidad (EasyOCR)**: GTSRB no tiene 40, 90 ni 110 km/h, así que un 40 se clasificaba como 60. Si la ResNet o CLIP dicen que es un límite de velocidad, el número se lee del recorte.
- **Semáforos**: YOLO-World los encuentra con el texto `traffic light` y el color encendido se lee en HSV (píxeles muy brillantes y saturados de rojo, ámbar o verde).
- **Validación cruzada ResNet ↔ CLIP**: CLIP dice a qué familia (forma + color) se parece el recorte. Si la ResNet elige una clase de otra familia y CLIP casi la descarta, los dos modelos se contradicen y la señal no se da por buena. Si CLIP ve un panel, una señal informativa azul o un peaje, se descarta y el asistente dice que lo ve pero no sabe leerlo. (Aportación de Adrián, adaptada para no usar CLIP como plan B.)
- **CLIP zero-shot** solo para las señales que GTSRB no tiene (aparcamiento, R-307/R-308) y para las 43 clases mientras no haya ResNet. Ya no se usa como plan B cuando la ResNet duda: con un 27,5 % de acierto empeoraba el resultado.
- **YOLO-World** recibe como texto `traffic sign`, `stop sign`, `road sign`, `speed limit sign`, `warning sign`, `circular traffic sign` y `triangular road sign`. Describir la forma subió la detección de 8 a 9 de 10 señales (señales reales de GTSRB pegadas en una foto de calle) sin añadir falsos positivos en fotos sin señales.
- **Líneas sobre la calzada segmentada**: **SegFormer** (Cityscapes) clasifica cada píxel y la pintura solo se busca sobre la clase «carretera». En fotos desde dentro del coche, el volante, las manos o un reflejo dejaban de parecer líneas. Encima se usa visión clásica: sin datos etiquetados, explicable y rápido, explicable y rápido. Se mide la fracción pintada y el número de trozos a lo largo de la recta ajustada. En vídeo se usa voto por mayoría entre frames. Antes se comprueba con **CLIP zero-shot** que la imagen sea una carretera vista desde el coche (`conf_calzada`): en las pruebas, una acera al sol y los cuellos de dos camisas salían como «línea discontinua». Con la comprobación, las carreteras dan 0,94-0,98 y el resto 0,00. Además, si más del 20 % de la calzada parece pintura, no se buscan líneas.
- **Riesgo de colisión (F2) con geometría**: Depth Anything V2 da los metros de cada píxel. El suelo se aleja al subir en la imagen y, para una cámara a altura H con focal f, su profundidad cambia por fila como |dD/dy| ≈ D²/(H·f); un obstáculo es una superficie vertical y su profundidad casi no cambia con la fila. Así se encuentran obstáculos en el carril **sin saber qué son** (una caja, un muro, un animal). YOLO-seg solo les pone nombre si coinciden con un objeto conocido. En vídeo, **TTC = distancia / velocidad de acercamiento** (ajuste lineal sobre 1,2 s; se reinicia si la distancia salta, porque es otro obstáculo) y se avisa por debajo de 3 s.
- **Distancia de los vehículos con nombre: pinhole con la ALTURA** de la caja (`d = H·f/h`), porque su altura real es conocida y no depende de si se ven de frente o de lado. Depth Anything da entre 1,4 y 2 veces más metros en las mismas escenas; sin una escena medida no sabemos cuál acierta, así que cada método se usa donde aporta: la profundidad para lo que no tiene clase.
- **Vídeo**: se analizan 5 fps (no 30) y a 960 px como máximo; ByteTrack mantiene los IDs y, si la distancia de un vehículo baja más de 1,5 m/s, se genera un aviso. En la pista de audio las frases van **en cola**: si salta un aviso mientras el asistente aún habla, espera a que termine en vez de pisarlo.
- **Generalización (F3) con visión + lenguaje**: el enunciado pide que funcione con cualquier objeto y escena. **Grounding DINO** localiza lo que dice una frase (otra familia de detector, basada en transformers, distinta de los YOLO de F1 y F2). Para **contar** se mira además la imagen en un mosaico de 2x2 trozos solapados: se quitan las cajas cortadas por un borde interior y se unen las repetidas. En la plaza pasa de 27 a 40 personas y en la calle cuenta 4 de 5 coches. **BLIP-VQA** responde preguntas abiertas («¿de qué color es…?», «¿es de noche?»): cualquier pregunta que no encaje en otra regla va aquí. «¿Qué ves?» usa **BLIP** (búsqueda por haces) y **MarianMT** traduce, quitando antes coletillas como *sitting on top of*.
- **Somnolencia (F4)**: las gafas van en la cabeza, así que una cabezada hace que la cámara apunte de golpe hacia abajo y la escena **suba** en la imagen. Unas gafas reales usarían su giroscopio; aquí lo medimos con **correlación de fase** (`cv2.phaseCorrelate`) entre frames seguidos, que da el desplazamiento vertical global. Se acumula, se pasa a grados con la focal y se compara con la mirada normal (media móvil de 4 s). Solo es cabezada si la mirada baja **más de 15°**, **en menos de 1 s** y se queda abajo al menos **0,2 s**: una cuesta o mirar abajo despacio no cuentan. Los umbrales se calibraron con un vídeo real (`data/ejemplos/videos/cabezada.mp4`, móvil en la frente): las cabezadas reales caen y rebotan en unos 0,3 s y bajan entre 24° y 33°, mientras que mirando alrededor con normalidad la mirada no pasa de 3,5°. Los vídeos de móvil se leen respetando la rotación de sus metadatos (`herramientas.LectorVideo`): sin eso, un vídeo grabado con el móvil del revés invierte el sentido del movimiento y las cabezadas no se detectan. Varias cabezadas en un minuto dan un aviso más fuerte. Se vigila en **todos** los vídeos y los avisos se dicen en el segundo exacto en que ocurren. Limitaciones: mirar el salpicadero de golpe también avisa (y no está mal) y con frames sin textura (de noche) la medida es menos fiable.
- **Diseño centrado en la persona**: resaltado de alto contraste (fondo atenuado, colores semáforo) y respuestas que **informan pero no deciden** («compruébalo tú»).

## Ajustes rápidos (`src/asistente/config.py`)

`whisper_modelo` (small/medium/turbo) · `tts_motor` (gtts/mms) · `metodo_distancia` (pinhole/depth) · `fov_horizontal_grados` · umbrales de distancia · `altura_camara_m`, `ratio_vertical`, `ttc_aviso_s` (F2) · `usar_ocr_velocidad`, `usar_segmentacion_carretera` (F1) · `conf_conteo`, `mosaico_conteo` (F3) · `video_fps_proceso` · `conf_min_gtsrb` · `conf_calzada` · `conf_general` · `cabezada_umbral_grados`, `cabezada_t_min`, `cabezada_t_bajada_max`.
Los parámetros de la zona de la calzada para las líneas están arriba del todo en `vision/lineas.py` (`ROI_*`): ajustadlos a vuestra cámara.
