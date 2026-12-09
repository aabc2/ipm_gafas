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
│   ├── traduccion.py         # es <-> en (diccionario + MarianMT) para YOLO-World y BLIP
│   ├── herramientas.py       # localizar ffmpeg y decodificar audio
│   ├── pipeline.py           # clase Asistente: entiende la petición y la pasa a su funcionalidad
│   ├── video.py              # bucle de vídeo genérico (muestreo, monitores, mezcla de audio)
│   ├── analisis_cabezadas.py # gráfica + vídeo anotado de las cabezadas (para calibrar)
│   ├── funcionalidades/      # UNA CLASE POR FUNCIONALIDAD, misma interfaz
│   │   ├── __init__.py       # registro: clave -> clase (se cargan solo al usarlas)
│   │   ├── base.py           # Funcionalidad, ProcesadorVideo, Salida, Aviso
│   │   ├── senales.py        # F1
│   │   ├── vehiculos.py      # F2
│   │   ├── general.py        # F3
│   │   └── somnolencia.py    # F4 (y monitor siempre activo en vídeo)
│   ├── vision/               # detectores de bajo nivel (no saben nada de preguntas)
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

Banco de 22 casos (`data/ejemplos/casos.csv`): 12 fotos y 2 fragmentos de vídeo de Wikimedia Commons con licencia libre (créditos en `data/ejemplos/CREDITOS.md`), 2 vídeos propios para la somnolencia, un caso límite, reformulaciones que diría alguien en la demo («Dime cuántos coches hay», «¿Puedes contar las personas?», «¿Ves una bicicleta?») y la pregunta en audio (gTTS) de cada caso.

**Qué cuenta como respuesta correcta:** debe contener las palabras de `respuesta_contiene` y, si el caso tiene `valor_referencia`, el primer número que dice debe caer en ese rango. Hay referencias en los recuentos y las distancias:
- c20: 5 coches contados a mano, se acepta de 4 a 6;
- c21: 1 persona, exacto;
- c16: la plaza tiene unas 100 personas con las del fondo, se exige al menos 40;
- c09: de 5 a 10 m, estimado a mano porque la escena no está medida.

Antes bastaba con que apareciera «cuento» o «metros», así que «cuento 2» y «cuento 20» aprobaban igual.

| Métrica | Resultado |
|---|---|
| Intención detectada (Whisper + router) | 22/22 (100 %) |
| Respuesta correcta | 20/22 (91 %); fallan c19 y c20 |
| WER de Whisper (`small`) | 0 % (audios sintéticos: con voz real y ruido será peor) |
| Tiempo medio por caso | ~8 s en total; ~2 s de visión y razonamiento (RTX 4060) |
| Tests unitarios (`pytest`) | 117 |

**Lo que se arregló gracias al banco:**
- **Horizonte bajo:** el cielo entraba en la zona de la calzada como «pintura». Ahora se descartan las manchas grandes que no son alargadas.
- **Varias líneas en un lado:** se mezclaban la línea central y la del borde. Ahora se usa RANSAC y se elige la recta del propio carril.
- **Avisos que se pisaban:** dos banners en el mismo frame se superponían. Ahora sale uno solo, el del vehículo más cercano, con «(y N más)».
- **Salpicadero:** en la dashcam de los vídeos, el salpicadero ocupaba la parte baja y el limpiaparabrisas parecía una línea. En vídeo se detecta con `DetectorCapo`, porque es la zona que no cambia entre frames, y se recorta.
- **c11, lluvia:** antes respondía «está permitido adelantar» por un único frame (de 60) en que la línea parecía discontinua. Ahora la respuesta de vídeo exige que la línea se haya clasificado en al menos la mitad de los frames y con un 75 % de acuerdo. Si no, dice que no la distingue con fiabilidad.
- **Multitudes:** YOLO-World a 640 px perdía la gente del fondo: contaba 20 personas en la plaza. A 1280 px (`imgsz_general`) cuenta 48, y en el parque deja de ver una persona fantasma.
- **Reformulaciones:** «¿Puedes contar las personas?», «Cuenta los coches», «¿Ves una bicicleta?» y «¿Ves algún perro?» salían como intención desconocida o equivocada. «Dime cuántos coches hay» buscaba el objeto «dime cuántos coches». Ahora tienen reglas y tests.

**Limitaciones que se ven en el banco:**
- **c19, señal descolorida:** una R-308 con el rojo amarillento por el sol se clasifica como «paso obligatorio por la derecha» al 93 %. Un clasificador de clases cerradas puede equivocarse con mucha seguridad ante algo que no ha visto así. El 98,9 % de GTSRB se mide con recortes limpios de señales conocidas; una escena real añade la detección, el recorte y señales que no se parecen a las de entrenamiento.
- **c20, coches tapados:** cuenta 3 coches de 5. Los otros dos están medio tapados por otro coche o cortados por el borde de la foto.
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
- **CLIP zero-shot** solo para las señales que GTSRB no tiene (aparcamiento, R-307/R-308) y para las 43 clases mientras no haya ResNet. Ya no se usa como plan B cuando la ResNet duda: con un 27,5 % de acierto empeoraba el resultado.
- **YOLO-World** recibe como texto `traffic sign`, `stop sign`, `road sign`, `speed limit sign`, `warning sign`, `circular traffic sign` y `triangular road sign`. Describir la forma subió la detección de 8 a 9 de 10 señales (señales reales de GTSRB pegadas en una foto de calle) sin añadir falsos positivos en fotos sin señales.
- **Líneas con visión clásica**: sin datos etiquetados, explicable y rápido. Se mide la fracción pintada y el número de trozos a lo largo de la recta ajustada. En vídeo se usa voto por mayoría entre frames. Antes se comprueba con **CLIP zero-shot** que la imagen sea una carretera vista desde el coche (`conf_calzada`): en las pruebas, una acera al sol y los cuellos de dos camisas salían como «línea discontinua». Con la comprobación, las carreteras dan 0,94-0,98 y el resto 0,00. Además, si más del 20 % de la calzada parece pintura, no se buscan líneas.
- **Distancia pinhole con la ALTURA** de la caja (`d = H·f/h`): no depende de si el coche se ve de frente o de lado. Se compara con Depth Anything V2 métrico. Limitaciones: FOV supuesto y vehículos cortados por el borde.
- **Vídeo**: se analizan 5 fps (no 30) y a 960 px como máximo; ByteTrack mantiene los IDs y, si la distancia de un vehículo baja más de 1,5 m/s, se genera un aviso. En la pista de audio las frases van **en cola**: si salta un aviso mientras el asistente aún habla, espera a que termine en vez de pisarlo.
- **Generalización (F3)**: el enunciado pide que funcione con cualquier objeto y escena. Reutilizamos **YOLO-World** (ya cargado para las señales) con el objeto que diga el usuario, así no hace falta otro detector. Como los modelos trabajan en inglés, el objeto se traduce: primero un diccionario (rápido y sin sorpresas) y, si no está, **MarianMT**. «¿Qué ves?» usa **BLIP** (búsqueda por haces, porque la voraz a veces se inventa frases) para describir y MarianMT para pasarlo al español, quitando antes coletillas como *sitting on top of*, que traducidas suenan a «un portátil sentado encima de la mesa».
- **Somnolencia (F4)**: las gafas van en la cabeza, así que una cabezada hace que la cámara apunte de golpe hacia abajo y la escena **suba** en la imagen. Unas gafas reales usarían su giroscopio; aquí lo medimos con **correlación de fase** (`cv2.phaseCorrelate`) entre frames seguidos, que da el desplazamiento vertical global. Se acumula, se pasa a grados con la focal y se compara con la mirada normal (media móvil de 4 s). Solo es cabezada si la mirada baja **más de 15°**, **en menos de 1 s** y se queda abajo al menos **0,2 s**: una cuesta o mirar abajo despacio no cuentan. Los umbrales se calibraron con un vídeo real (`data/ejemplos/videos/cabezada.mp4`, móvil en la frente): las cabezadas reales caen y rebotan en unos 0,3 s y bajan entre 24° y 33°, mientras que mirando alrededor con normalidad la mirada no pasa de 3,5°. Los vídeos de móvil se leen respetando la rotación de sus metadatos (`herramientas.LectorVideo`): sin eso, un vídeo grabado con el móvil del revés invierte el sentido del movimiento y las cabezadas no se detectan. Varias cabezadas en un minuto dan un aviso más fuerte. Se vigila en **todos** los vídeos y los avisos se dicen en el segundo exacto en que ocurren. Limitaciones: mirar el salpicadero de golpe también avisa (y no está mal) y con frames sin textura (de noche) la medida es menos fiable.
- **Diseño centrado en la persona**: resaltado de alto contraste (fondo atenuado, colores semáforo) y respuestas que **informan pero no deciden** («compruébalo tú»).

## Ajustes rápidos (`src/asistente/config.py`)

`whisper_modelo` (small/medium/turbo) · `tts_motor` (gtts/mms) · `metodo_distancia` (pinhole/depth) · `fov_horizontal_grados` · umbrales de distancia · `video_fps_proceso` · `conf_min_gtsrb` · `conf_calzada` · `conf_general` · `cabezada_umbral_grados`, `cabezada_t_min`, `cabezada_t_bajada_max`.
Los parámetros de la zona de la calzada para las líneas están arriba del todo en `vision/lineas.py` (`ROI_*`): ajustadlos a vuestra cámara.
