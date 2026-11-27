"""
Menu de recetas con gestos (MediaPipe) y voz con palabra clave (Vosk),
interfaz hecha con PyQt6 a pantalla completa.

Estructura de carpetas esperada (igual que main.py):
    app_qt.py
    models/
        gesture_recognizer.task
        vosk-model-small-es-...   (cualquier carpeta que empiece con "vosk-model")

Uso:
    - Gesto "Pointing_Up" (dedo indice hacia arriba): el menu sube con animacion.
    - Gesto "Thumb_Down" (pulgar hacia abajo): el menu baja.
    - Gesto "Victory" (V con dos dedos): receta siguiente. "Thumb_Up" (pulgar arriba): anterior.
    - Voz: di la PALABRA_CLAVE y luego "abrir recetas", "cerrar recetas",
      "siguiente receta" o "anterior receta".
    - Teclado (para pruebas): M abre/cierra el menu; Q o ESC salen.
"""

import json
import queue
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import sounddevice as sd
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PyQt6.QtCore import (
    QEasingCurve,
    QPoint,
    QPropertyAnimation,
    QRectF,
    Qt,
    QThread,
    pyqtSignal,
)
from PyQt6.QtGui import QColor, QImage, QPainter
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QLabel,
    QLineEdit,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)
from vosk import KaldiRecognizer, Model, SetLogLevel

from recetas import RECETAS

# --------------------------------------------------------------------------
# Configuracion
# --------------------------------------------------------------------------
BASE = Path(__file__).parent
MODELOS = BASE / "models"
MODELO_GESTOS = MODELOS / "gesture_recognizer.task"

PALABRA_CLAVE = "asistente"
SEGUNDOS_ESCUCHA = 7

FRAMES_CONFIRMACION = 8       # cuadros seguidos para confirmar un gesto
ENFRIAMIENTO = 1.5            # segundos minimos entre dos disparos del mismo gesto
CONFIANZA_MINIMA = 0.6

DURACION_ANIMACION_MS = 450   # duracion de la animacion del menu
ANCHO_PANEL = 0.85            # fraccion del ancho de la pantalla
ALTO_PANEL = 0.62             # fraccion del alto de la pantalla

# Gesto -> accion (Closed_Fist, Open_Palm, Pointing_Up, Thumb_Down, Thumb_Up, Victory, ILoveYou)
GESTO_A_ACCION = {
    "Pointing_Up": "abrir_menu",
    "Thumb_Down": "cerrar_menu",
    "Victory": "siguiente",
    "Thumb_Up": "anterior",
}

# Frase hablada -> accion. Evito palabras con acento porque no estoy seguro
# de como las escribe el modelo de Vosk.
COMANDOS_VOZ = {
    "abrir recetas": "abrir_menu",
    "mostrar recetas": "abrir_menu",
    "cerrar recetas": "cerrar_menu",
    "ocultar recetas": "cerrar_menu",
    "siguiente receta": "siguiente",
    "anterior receta": "anterior",
    "salir": "salir",
}


def buscar_modelo_vosk() -> Path:
    """Devuelve la primera carpeta dentro de models/ que empiece con 'vosk-model'."""
    for carpeta in MODELOS.iterdir():
        if carpeta.is_dir() and carpeta.name.startswith("vosk-model"):
            return carpeta
    raise FileNotFoundError("No encontré un modelo de Vosk dentro de la carpeta models/")


# --------------------------------------------------------------------------
# Estilos (QSS: el "CSS" de Qt)
# --------------------------------------------------------------------------
ESTILO = """
QWidget { font-family: "Segoe UI"; }

/* ---- Panel del menu ---- */
#panel {
    background: white;
    border-top-left-radius: 28px;
    border-top-right-radius: 28px;
}
#encabezado {
    background: #D9D9D9;
    border-top-left-radius: 28px;
    border-top-right-radius: 28px;
}
#titulo {
    font-size: 34px;
    color: black;
    padding-bottom: 6px;
    border-bottom: 2px solid black;
}
#busqueda {
    background: white;
    color: black;
    border: 1px solid black;
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 18px;
}
#ayuda { font-size: 16px; color: black; }

QScrollArea { background: transparent; border: none; }
QScrollArea > QWidget > QWidget { background: transparent; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 4px; }
QScrollBar::handle:vertical { background: #BDBDBD; border-radius: 4px; min-height: 30px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }

/* ---- Tarjetas de receta ---- */
#tarjeta {
    background: #D9D9D9;
    border: 2px solid transparent;
    border-radius: 16px;
}
#tarjeta[seleccionada="si"] { border: 2px solid #1EA7FD; }
#tarjetaTitulo { font-size: 22px; color: black; }
#tarjetaDetalle { font-size: 17px; color: black; }

/* ---- Indicador de microfono ---- */
#circulo {
    background: #55A630;
    border: 4px solid #CDCDCD;
    border-radius: 38px;
}
#circulo[activo="si"] { background: #FF8C00; }
#etiquetaVoz { color: white; font-size: 18px; }

/* ---- Informacion de depuracion ---- */
#hud {
    color: white;
    background: rgba(0, 0, 0, 110);
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 16px;
}
"""


def repintar(widget):
    """Obliga a Qt a volver a aplicar el estilo despues de cambiar una propiedad."""
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()


# --------------------------------------------------------------------------
# Widgets
# --------------------------------------------------------------------------
class VideoWidget(QWidget):
    """Dibuja la imagen de la camara cubriendo todo el widget (recorta lo que sobre)."""

    def __init__(self, padre=None):
        super().__init__(padre)
        self._imagen = None

    def poner_imagen(self, imagen: QImage):
        self._imagen = imagen
        self.update()

    def paintEvent(self, evento):
        pintor = QPainter(self)
        pintor.fillRect(self.rect(), QColor("#1E1E1E"))
        if self._imagen is None:
            return
        pintor.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        iw, ih = self._imagen.width(), self._imagen.height()
        ancho, alto = self.width(), self.height()
        escala = max(ancho / iw, alto / ih)
        sw, sh = ancho / escala, alto / escala
        origen = QRectF((iw - sw) / 2, (ih - sh) / 2, sw, sh)
        pintor.drawImage(QRectF(0, 0, ancho, alto), self._imagen, origen)


class TarjetaReceta(QFrame):
    def __init__(self, numero: int, receta: dict):
        super().__init__()
        self.setObjectName("tarjeta")
        self.receta = receta
        self.setProperty("seleccionada", "no")

        capa = QVBoxLayout(self)
        capa.setContentsMargins(16, 12, 16, 12)
        capa.setSpacing(6)

        titulo = QLabel(f"Receta {numero}: {receta['nombre']}")
        titulo.setObjectName("tarjetaTitulo")
        detalle = QLabel(f"Dificultad: {receta['dificultad']}      Tiempo: {receta['tiempo']}")
        detalle.setObjectName("tarjetaDetalle")
        capa.addWidget(titulo)
        capa.addWidget(detalle)

    def seleccionar(self, si: bool):
        self.setProperty("seleccionada", "si" if si else "no")
        repintar(self)


class PanelRecetas(QFrame):
    def __init__(self, padre=None):
        super().__init__(padre)
        self.setObjectName("panel")

        raiz = QVBoxLayout(self)
        raiz.setContentsMargins(0, 0, 0, 0)
        raiz.setSpacing(0)

        # Encabezado gris: titulo, buscador y ayuda
        encabezado = QFrame()
        encabezado.setObjectName("encabezado")
        capa_enc = QVBoxLayout(encabezado)
        capa_enc.setContentsMargins(44, 30, 44, 18)
        capa_enc.setSpacing(12)

        self.titulo = QLabel("Recetas")
        self.titulo.setObjectName("titulo")
        self.busqueda = QLineEdit()
        self.busqueda.setObjectName("busqueda")
        self.busqueda.setPlaceholderText("Buscar recetas")
        # Evita que el buscador capture el teclado al abrir la app
        self.busqueda.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.ayuda = QLabel('Di: buscar receta para buscar. Di: "Ver receta" para iniciar la receta 1')
        self.ayuda.setObjectName("ayuda")

        capa_enc.addWidget(self.titulo)
        capa_enc.addWidget(self.busqueda)
        capa_enc.addWidget(self.ayuda)
        raiz.addWidget(encabezado)

        # Lista de tarjetas con desplazamiento
        contenedor = QWidget()
        capa_lista = QVBoxLayout(contenedor)
        capa_lista.setContentsMargins(44, 24, 44, 24)
        capa_lista.setSpacing(20)

        self.tarjetas = []
        for i, receta in enumerate(RECETAS, start=1):
            tarjeta = TarjetaReceta(i, receta)
            self.tarjetas.append(tarjeta)
            capa_lista.addWidget(tarjeta)
        capa_lista.addStretch()

        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        self.area.setWidget(contenedor)
        raiz.addWidget(self.area)

        self.seleccionada = 0
        self.tarjetas[0].seleccionar(True)
        self.busqueda.textChanged.connect(self.filtrar)

    def filtrar(self, texto: str):
        texto = texto.strip().lower()
        for tarjeta in self.tarjetas:
            tarjeta.setVisible(texto in tarjeta.receta["nombre"].lower())
        # Si la tarjeta seleccionada quedo oculta, selecciona la primera visible
        if self.tarjetas[self.seleccionada].isHidden():
            visibles = self._indices_visibles()
            if visibles:
                self.seleccionar(visibles[0])

    def _indices_visibles(self):
        return [i for i, t in enumerate(self.tarjetas) if not t.isHidden()]

    def seleccionar(self, indice: int):
        """Resalta la tarjeta con borde azul y la desplaza hasta que quede visible."""
        self.tarjetas[self.seleccionada].seleccionar(False)
        self.seleccionada = indice
        tarjeta = self.tarjetas[indice]
        tarjeta.seleccionar(True)
        self.area.ensureWidgetVisible(tarjeta, 0, 20)

    def mover_seleccion(self, paso: int):
        """paso = +1 siguiente, -1 anterior. Da la vuelta al llegar al final de la lista."""
        visibles = self._indices_visibles()
        if not visibles:
            return
        if self.seleccionada in visibles:
            posicion = (visibles.index(self.seleccionada) + paso) % len(visibles)
        else:
            posicion = 0
        self.seleccionar(visibles[posicion])

    def poner_escuchando(self, escuchando: bool):
        self.titulo.setText("Escuchando instrucciones ^-^" if escuchando else "Recetas")


# --------------------------------------------------------------------------
# Hilos: gestos y voz
# --------------------------------------------------------------------------
class HiloGestos(QThread):
    frame = pyqtSignal(QImage)
    gesto_actual = pyqtSignal(str)       # cambia cuando cambia el gesto visto
    gesto_confirmado = pyqtSignal(str)   # se mantuvo varios cuadros seguidos
    error = pyqtSignal(str)

    def run(self):
        camara = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # CAP_DSHOW acelera el inicio en Windows
        if not camara.isOpened():
            self.error.emit("No se pudo abrir la camara")
            return
        camara.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camara.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        opciones = vision.GestureRecognizerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(MODELO_GESTOS)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
        )

        inicio = time.monotonic()
        previo, contador = "None", 0
        ultimo_disparo = {}

        try:
            with vision.GestureRecognizer.create_from_options(opciones) as reconocedor:
                while not self.isInterruptionRequested():
                    ok, imagen_bgr = camara.read()
                    if not ok:
                        break
                    imagen_bgr = cv2.flip(imagen_bgr, 1)  # efecto espejo
                    rgb = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)

                    imagen_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    marca_ms = int((time.monotonic() - inicio) * 1000)  # debe ir creciendo
                    resultado = reconocedor.recognize_for_video(imagen_mp, marca_ms)

                    gesto = "None"
                    if resultado.gestures:
                        categoria = resultado.gestures[0][0]
                        if categoria.score >= CONFIANZA_MINIMA:
                            gesto = categoria.category_name
                        alto, ancho = rgb.shape[:2]
                        for punto in resultado.hand_landmarks[0]:
                            cv2.circle(rgb, (int(punto.x * ancho), int(punto.y * alto)),
                                       4, (0, 255, 0), -1)

                    # Confirmacion: el gesto debe mantenerse varios cuadros seguidos
                    if gesto == previo:
                        contador += 1
                    else:
                        previo, contador = gesto, 1
                        self.gesto_actual.emit(gesto)

                    if contador == FRAMES_CONFIRMACION and gesto != "None":
                        ahora = time.monotonic()
                        if ahora - ultimo_disparo.get(gesto, 0) > ENFRIAMIENTO:
                            ultimo_disparo[gesto] = ahora
                            self.gesto_confirmado.emit(gesto)

                    alto, ancho = rgb.shape[:2]
                    qimagen = QImage(rgb.data, ancho, alto, rgb.strides[0],
                                     QImage.Format.Format_RGB888).copy()
                    self.frame.emit(qimagen)
        except Exception as e:  # noqa: BLE001
            self.error.emit(f"Error en gestos: {e}")
        finally:
            camara.release()


class HiloVoz(QThread):
    estado = pyqtSignal(str)          # "espera" o "activo"
    comando = pyqtSignal(str, str)    # (accion, frase)
    error = pyqtSignal(str)

    def run(self):
        try:
            SetLogLevel(-1)  # silencia los mensajes internos de Vosk
            modelo = Model(str(buscar_modelo_vosk()))

            # Dos reconocedores con gramaticas distintas:
            #   rec_clave: solo conoce la palabra clave (modo espera, siempre activo)
            #   rec_cmd:   solo conoce los comandos (modo activo, unos segundos)
            rec_clave = KaldiRecognizer(
                modelo, 16000, json.dumps([PALABRA_CLAVE, "[unk]"], ensure_ascii=False)
            )
            rec_cmd = KaldiRecognizer(
                modelo, 16000, json.dumps(list(COMANDOS_VOZ) + ["[unk]"], ensure_ascii=False)
            )

            audio = queue.Queue()

            def callback(datos, frames, tiempo, estado_audio):
                audio.put(bytes(datos))

            activo = False
            activo_hasta = 0.0

            with sd.RawInputStream(
                samplerate=16000, blocksize=4000, dtype="int16", channels=1, callback=callback
            ):
                while not self.isInterruptionRequested():
                    try:
                        datos = audio.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    ahora = time.monotonic()

                    if ahora < activo_hasta:
                        # MODO ACTIVO: buscar un comando
                        if rec_cmd.AcceptWaveform(datos):
                            texto = json.loads(rec_cmd.Result()).get("text", "").strip()
                            if texto in COMANDOS_VOZ:
                                self.comando.emit(COMANDOS_VOZ[texto], texto)
                                activo, activo_hasta = False, 0.0
                                self.estado.emit("espera")
                                rec_clave.Reset()
                    else:
                        # MODO ESPERA: solo la palabra clave
                        if activo:  # se acabo el tiempo sin comando
                            activo = False
                            self.estado.emit("espera")
                            rec_clave.Reset()

                        if rec_clave.AcceptWaveform(datos):
                            texto = json.loads(rec_clave.Result()).get("text", "")
                        else:
                            # El resultado parcial reacciona sin esperar el silencio
                            texto = json.loads(rec_clave.PartialResult()).get("partial", "")

                        if PALABRA_CLAVE in texto.split():
                            rec_clave.Reset()
                            rec_cmd.Reset()
                            activo, activo_hasta = True, ahora + SEGUNDOS_ESCUCHA
                            self.estado.emit("activo")
        except Exception as e:  # noqa: BLE001
            self.error.emit(f"Error en voz: {e}")


# --------------------------------------------------------------------------
# Ventana principal
# --------------------------------------------------------------------------
class Ventana(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Recetas por gestos y voz")

        # Orden de creacion = orden de apilamiento (el panel queda encima de todo)
        self.video = VideoWidget(self)

        self.hud = QLabel("Gesto: None\nÚltimo: -", self)
        self.hud.setObjectName("hud")

        self.circulo = QFrame(self)
        self.circulo.setObjectName("circulo")
        self.circulo.setFixedSize(76, 76)
        self.circulo.setProperty("activo", "no")

        self.etiqueta_voz = QLabel(f'Di "{PALABRA_CLAVE}"', self)
        self.etiqueta_voz.setObjectName("etiquetaVoz")
        self.etiqueta_voz.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.panel = PanelRecetas(self)

        # Animacion de desplazamiento del panel
        self.abierto = False
        self.animacion = QPropertyAnimation(self.panel, b"pos", self)
        self.animacion.setDuration(DURACION_ANIMACION_MS)

        # Hilos
        self.hilo_gestos = HiloGestos()
        self.hilo_gestos.frame.connect(self.video.poner_imagen)
        self.hilo_gestos.gesto_actual.connect(self.al_gesto_actual)
        self.hilo_gestos.gesto_confirmado.connect(self.al_gesto_confirmado)
        self.hilo_gestos.error.connect(self.al_error)

        self.hilo_voz = HiloVoz()
        self.hilo_voz.estado.connect(self.al_estado_voz)
        self.hilo_voz.comando.connect(self.al_comando_voz)
        self.hilo_voz.error.connect(self.al_error)

        self._gesto_texto = "None"
        self._ultimo = "-"

        self.hilo_gestos.start()
        self.hilo_voz.start()

    # ---- Posicion y animacion del panel ----
    def _x_panel(self):
        return (self.width() - self.panel.width()) // 2

    def _y_panel(self, abierto: bool):
        return self.height() - self.panel.height() if abierto else self.height()

    def _mover_panel(self, abrir: bool):
        if abrir == self.abierto:
            return
        self.abierto = abrir
        self.animacion.stop()
        self.animacion.setStartValue(self.panel.pos())
        self.animacion.setEndValue(QPoint(self._x_panel(), self._y_panel(abrir)))
        self.animacion.setEasingCurve(
            QEasingCurve.Type.OutCubic if abrir else QEasingCurve.Type.InCubic
        )
        self.animacion.start()

    def resizeEvent(self, evento):
        super().resizeEvent(evento)
        ancho, alto = self.width(), self.height()
        self.video.setGeometry(0, 0, ancho, alto)
        self.panel.resize(int(ancho * ANCHO_PANEL), int(alto * ALTO_PANEL))
        if self.animacion.state() != QPropertyAnimation.State.Running:
            self.panel.move(self._x_panel(), self._y_panel(self.abierto))
        self.circulo.move((ancho - self.circulo.width()) // 2, alto - 150)
        self.etiqueta_voz.setGeometry(0, alto - 62, ancho, 30)
        self.hud.move(20, 20)
        self.hud.adjustSize()

    # ---- Eventos ----
    def ejecutar(self, accion: str, origen: str, detalle: str):
        if accion == "abrir_menu":
            self._mover_panel(True)
        elif accion == "cerrar_menu":
            self._mover_panel(False)
        elif accion == "siguiente" and self.abierto:
            self.panel.mover_seleccion(+1)
        elif accion == "anterior" and self.abierto:
            self.panel.mover_seleccion(-1)
        elif accion == "salir":
            self.close()
        self._ultimo = f"{origen}: {detalle}"
        self._actualizar_hud()

    def _actualizar_hud(self):
        self.hud.setText(f"Gesto: {self._gesto_texto}\nÚltimo: {self._ultimo}")
        self.hud.adjustSize()

    def al_gesto_actual(self, gesto: str):
        self._gesto_texto = gesto
        self._actualizar_hud()

    def al_gesto_confirmado(self, gesto: str):
        accion = GESTO_A_ACCION.get(gesto)
        if accion:
            self.ejecutar(accion, "gesto", gesto)

    def al_comando_voz(self, accion: str, frase: str):
        self.ejecutar(accion, "voz", frase)

    def al_estado_voz(self, estado: str):
        activo = estado == "activo"
        self.circulo.setProperty("activo", "si" if activo else "no")
        repintar(self.circulo)
        self.etiqueta_voz.setText("Escuchando comando..." if activo else f'Di "{PALABRA_CLAVE}"')
        self.panel.poner_escuchando(activo)

    def al_error(self, mensaje: str):
        print(mensaje)
        self._ultimo = mensaje
        self._actualizar_hud()

    def keyPressEvent(self, evento):
        if evento.key() in (Qt.Key.Key_Q, Qt.Key.Key_Escape):
            self.close()
        elif evento.key() == Qt.Key.Key_M:  # atajo de pruebas
            self._mover_panel(not self.abierto)
        else:
            super().keyPressEvent(evento)

    def closeEvent(self, evento):
        for hilo in (self.hilo_gestos, self.hilo_voz):
            hilo.requestInterruption()
        for hilo in (self.hilo_gestos, self.hilo_voz):
            hilo.wait(3000)
        super().closeEvent(evento)


def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(ESTILO)
    ventana = Ventana()
    ventana.showFullScreen()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()