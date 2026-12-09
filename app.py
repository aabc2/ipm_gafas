"""Interfaz de demostración con Gradio.

    uv run app.py      ->  abrir http://localhost:7860 (también desde Windows si usas WSL)

El navegador se encarga del micrófono y la webcam, así que funciona igual en WSL.
"""
import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from asistente.pipeline import Asistente  # noqa: E402

asistente = Asistente()


def imagen(img_path, audio_path, texto):
    if not img_path:
        raise gr.Error("Sube una imagen")
    if not audio_path and not texto:
        raise gr.Error("Graba o sube una pregunta (o escríbela)")
    r = asistente.procesar(img_path, audio=audio_path or None, texto=None if audio_path else texto)
    return r.imagen_rgb, r.resumen(), str(r.ruta_audio) if r.ruta_audio else None


def video(video_path, audio_path, texto):
    if not video_path:
        raise gr.Error("Sube un vídeo")
    if not audio_path and not texto:
        raise gr.Error("Graba o sube una pregunta (o escríbela)")
    r = asistente.procesar_video(video_path, audio=audio_path or None, texto=None if audio_path else texto)
    return str(r.ruta_video), r.resumen()


EJEMPLOS = ("Ejemplos: «¿Qué significa esa señal?», «¿Puedo adelantar?», «¿Puedo aparcar aquí?», "
            "«¿Tengo prioridad?», «¿A qué velocidad puedo ir?», «Resalta los coches», "
            "«¿A qué distancia está el coche de delante?», «¿Hay algún peatón?», «Márcame la papelera», "
            "«¿Cuántas personas hay?», «¿Qué ves?» y, con vídeo, «Avísame si me duermo» "
            "(las cabezadas se vigilan siempre en los vídeos).")

with gr.Blocks(title="Asistente AR de conducción") as demo:
    gr.Markdown("# 🕶️ Asistente AR de conducción\n" + EJEMPLOS)
    with gr.Tab("Imagen"):
        with gr.Row():
            with gr.Column():
                i_img = gr.Image(type="filepath", label="Lo que ven las gafas", sources=["upload", "webcam"])
                i_audio = gr.Audio(type="filepath", sources=["microphone", "upload"], label="Pregunta (voz)")
                i_txt = gr.Textbox(label="…o escríbela (solo si no hay audio)")
                i_btn = gr.Button("Preguntar", variant="primary")
            with gr.Column():
                o_img = gr.Image(label="Vista anotada")
                o_audio = gr.Audio(label="Respuesta", autoplay=True)
                o_txt = gr.Textbox(label="Detalle", lines=5)
        i_btn.click(imagen, [i_img, i_audio, i_txt], [o_img, o_txt, o_audio])

    with gr.Tab("Vídeo"):
        with gr.Row():
            with gr.Column():
                v_vid = gr.Video(label="Vídeo de las gafas")
                v_audio = gr.Audio(type="filepath", sources=["microphone", "upload"], label="Pregunta (voz)")
                v_txt = gr.Textbox(label="…o escríbela")
                v_btn = gr.Button("Procesar vídeo", variant="primary")
            with gr.Column():
                ov = gr.Video(label="Vídeo anotado con voz")
                ot = gr.Textbox(label="Detalle", lines=6)
        v_btn.click(video, [v_vid, v_audio, v_txt], [ov, ot])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0")
