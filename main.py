"""
Menu de recetas con gestos (MediaPipe) y voz con palabra clave (Vosk),
interfaz hecha con PyQt6 a pantalla completa.

Estructura de carpetas esperada (igual que main.py):
    app_qt.py
    recetas.py
    models/
        gesture_recognizer.task
        vosk-model-small-es-...   (cualquier carpeta que empiece con "vosk-model")

Gestos:
    Victory      (V con dos dedos)     : abre el menu
    Thumb_Down   (pulgar abajo)        : cierra el menu
    Pointing_Up  (dedo indice arriba)  : receta siguiente / paso siguiente
    Thumb_Up     (pulgar arriba)       : receta anterior / paso anterior
    Open_Palm    (palma abierta)       : aceptar (en la lista abre la receta; en la receta la comienza)
    ILoveYou     (mano "te quiero")    : volver a la lista
    Closed_Fist  (puno cerrado)        : pausa / continuar: calla la lectura y pausa el temporizador;
                                         si ya estaba en pausa, los continua

Voz (di primero la PALABRA_CLAVE):
    "abrir recetas", "cerrar recetas", "siguiente receta", "anterior receta",
    "ver receta", "comenzar receta", "siguiente paso", "anterior paso",
    "volver a la lista", "leer ingredientes", "leer materiales", "leer paso",
    "detener lectura", "pausar", "continuar", "temporizador cinco minutos",
    "cancelar temporizador", "salir"

Teclado (para pruebas):
    M abre/cierra el menu, flechas arriba/abajo navegan, Enter acepta,
    Retroceso vuelve a la lista, Q o ESC salen.
    T inicia un temporizador de prueba (30 s), P pausa/reanuda.
"""

from collections import deque
import html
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
    QObject,
    QPoint,
    QPropertyAnimation,
    QRect,
    QRectF,
    Qt,
    QThread,
    QTimer,
    QUrl,
    pyqtSignal,
)
from PyQt6.QtGui import QColor, QImage, QPainter, QPainterPath, QPalette, QPen, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
from vosk import KaldiRecognizer, Model, SetLogLevel

try:
    from PyQt6.QtMultimedia import QSoundEffect  # sonido de la alarma
except ImportError:  # sin QtMultimedia se usa el pitido del sistema
    QSoundEffect = None

from narrador import Narrador
from recetas import RECETAS

# --------------------------------------------------------------------------
# Configuracion
# --------------------------------------------------------------------------
BASE = Path(__file__).parent
MODELOS = BASE / "models"
MODELO_GESTOS = MODELOS / "gesture_recognizer.task"

TAM_MINIATURA = 96             # lado de la miniatura de la lista, en pixeles
RADIO_MINIATURA = 20           # redondeo de sus esquinas

PALABRA_CLAVE = "asistente"
SEGUNDOS_ESCUCHA = 5

VENTANA_GESTOS = 10
CUADROS_GESTO_DEFECTO = 6
CUADROS_GESTO = {"ILoveYou": 5}     # gestos dificiles de mantener limpios: piden menos cuadros
ENFRIAMIENTO = 1.5            # segundos minimos entre dos disparos del mismo gesto
CONFIANZA_MINIMA = 0.55
CONFIANZA_GESTO = {"ILoveYou": 0.4}  # confianza minima propia (el resto usa CONFIANZA_MINIMA)

DURACION_ANIMACION_MS = 450   # duracion de la animacion del menu
ANCHO_PANEL = 1.0            # fraccion del ancho de la pantalla
ALTO_PANEL = 0.91             # fraccion del alto (deja arriba una franja para el temporizador)

# Camara: al abrir el menu se reduce a una ventanita dentro del encabezado
ANCHO_CAMARA_MINI = 160
ALTO_CAMARA_MINI = 90
RADIO_CAMARA_MINI = 18

SONIDO_ALARMA = BASE / "assets" / "alarma.wav"
VOLUMEN_ALARMA = 0.9

# Si es True, al comenzar la receta y al cambiar de paso se lee el paso en voz alta
LEER_PASOS_AUTOMATICO = True

LEER_OPCIONES_AL_ABRIR = True

LEER_SELECCION_LISTA = True

# Si es True, la app confirma hablando lo que hace ("abriendo la receta 2", "temporizador iniciado"...)
CONFIRMACIONES_HABLADAS = True

# Segundos que suena la alarma del temporizador (el sonido se repite cada 2 segundos)
SEGUNDOS_ALARMA = 8

# Gesto -> accion (Closed_Fist, Open_Palm, Pointing_Up, Thumb_Down, Thumb_Up, Victory, ILoveYou)
GESTO_A_ACCION = {
    "Victory": "abrir_menu",
    "Thumb_Down": "cerrar_menu",
    "Pointing_Up": "siguiente",
    "Thumb_Up": "anterior",
    "Open_Palm": "aceptar",
    "ILoveYou": "volver",
    "Closed_Fist": "alternar_pausa",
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
    "siguiente paso": "siguiente",
    "anterior paso": "anterior",
    "ver receta": "ver_receta",
    "comenzar receta": "comenzar_receta",
    "volver a la lista": "volver",
    "regresar a la lista": "volver",
    "leer ingredientes": "leer_ingredientes",
    "leer materiales": "leer_materiales",
    "leer paso": "leer_paso",
    "detener lectura": "detener_lectura",
    "silencio": "detener_lectura",
    "salir": "salir",
    "buscar receta": "buscar_receta",
    "limpiar busqueda": "limpiar_busqueda",
    "borrar busqueda": "limpiar_busqueda",
    "pausar": "pausar",
    "continuar": "reanudar",
    "cancelar temporizador": "cancelar_temporizador",
    "hola": "saludar",
}

# Temporizadores por voz: "temporizador cinco minutos" -> accion "temporizador:300"
NUMEROS_VOZ = {1: "un", 2: "dos", 3: "tres", 4: "cuatro", 5: "cinco",
               10: "diez", 15: "quince", 20: "veinte", 30: "treinta"}
for _n, _palabra in NUMEROS_VOZ.items():
    _unidad = "minuto" if _n == 1 else "minutos"
    COMANDOS_VOZ[f"temporizador {_palabra} {_unidad}"] = f"temporizador:{_n * 60}"
COMANDOS_VOZ["temporizador treinta segundos"] = "temporizador:30"


def buscar_modelo_vosk() -> Path:
    """Devuelve la primera carpeta dentro de models/ que empiece con 'vosk-model'."""
    for carpeta in MODELOS.iterdir():
        if carpeta.is_dir() and carpeta.name.startswith("vosk-model"):
            return carpeta
    raise FileNotFoundError("No encontré un modelo de Vosk dentro de la carpeta models/")

def cargar_miniatura(ruta, lado=TAM_MINIATURA, radio=RADIO_MINIATURA):
    """Carga una foto, la recorta cuadrada desde el centro y le redondea las esquinas.

    Devuelve None si la receta no tiene foto o el archivo no existe / no se puede leer.
    """
    if not ruta:
        return None
    archivo = BASE / ruta
    if not archivo.exists():
        return None
    original = QPixmap(str(archivo))
    if original.isNull():
        return None

    factor = 2  # se dibuja al doble de resolucion para que se vea nitida
    grande = lado * factor
    escalada = original.scaled(
        grande, grande,
        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
        Qt.TransformationMode.SmoothTransformation,
    )
    recorte = escalada.copy(
        (escalada.width() - grande) // 2, (escalada.height() - grande) // 2, grande, grande
    )
    resultado = QPixmap(grande, grande)
    resultado.fill(Qt.GlobalColor.transparent)
    pintor = QPainter(resultado)
    pintor.setRenderHint(QPainter.RenderHint.Antialiasing)
    contorno = QPainterPath()
    contorno.addRoundedRect(QRectF(0, 0, grande, grande), radio * factor, radio * factor)
    pintor.setClipPath(contorno)
    pintor.drawPixmap(0, 0, recorte)
    pintor.end()
    resultado.setDevicePixelRatio(factor)
    return resultado


def formato_tiempo(segundos: int) -> str:
    """90 -> '01:30'."""
    return f"{segundos // 60:02d}:{segundos % 60:02d}"


def formato_hablado(segundos: int) -> str:
    """300 -> '5 minutos' (para que el narrador lo diga)."""
    if segundos < 60:
        return f"{segundos} segundos"
    minutos = segundos // 60
    return "1 minuto" if minutos == 1 else f"{minutos} minutos"


def cargar_estilo(ruta: Path) -> str:
    return ruta.read_text(encoding="utf-8")

def repintar(widget):
    """Obliga a Qt a volver a aplicar el estilo despues de cambiar una propiedad."""
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()


# --------------------------------------------------------------------------
# Widgets
# --------------------------------------------------------------------------
class VideoWidget(QWidget):
    """Dibuja la imagen de la camara cubriendo todo el widget (recorta lo que sobre).

    En modo mini (menu abieQrto) tiene esquinas redondeadas y un borde crema.
    """

    def __init__(self, padre=None):
        super().__init__(padre)
        self._imagen = None
        self.radio = 0

    def poner_modo_mini(self, si: bool):
        self.radio = RADIO_CAMARA_MINI if si else 0
        self.update()

    def poner_imagen(self, imagen: QImage):
        self._imagen = imagen
        self.update()

    def paintEvent(self, evento):
        pintor = QPainter(self)
        pintor.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        marco = QRectF(self.rect())
        if self.radio:
            recorte = QPainterPath()
            recorte.addRoundedRect(marco, self.radio, self.radio)
            pintor.setClipPath(recorte)
        pintor.fillRect(self.rect(), QColor("#1E1E1E"))
        if self._imagen is not None:
            iw, ih = self._imagen.width(), self._imagen.height()
            ancho, alto = self.width(), self.height()
            escala = max(ancho / iw, alto / ih)
            sw, sh = ancho / escala, alto / escala
            origen = QRectF((iw - sw) / 2, (ih - sh) / 2, sw, sh)
            pintor.drawImage(QRectF(0, 0, ancho, alto), self._imagen, origen)
        if self.radio:
            pintor.setClipping(False)
            pintor.setPen(QPen(QColor("#fdfbed"), 3))
            pintor.setBrush(Qt.BrushStyle.NoBrush)
            pintor.drawRoundedRect(marco.adjusted(1.5, 1.5, -1.5, -1.5), self.radio, self.radio)


def comando(texto: str) -> str:
    """Resalta un comando de voz dentro de un texto de ayuda (color Ball)."""
    return f"<span style='color:#d93a1a; font-weight:bold;'>«{texto}»</span>"


class OndaVoz(QWidget):
    """Barras de sonido del encabezado: quietas en espera, animadas al escuchar."""

    ALTURAS = (0.3, 0.55, 0.9, 0.45, 0.75, 1.0, 0.5, 0.7, 0.35, 0.6, 0.25)

    def __init__(self, padre=None):
        super().__init__(padre)
        self.setFixedSize(len(self.ALTURAS) * 9, 40)
        self._fase = 0
        self._activa = False
        self._reloj = QTimer(self)
        self._reloj.setInterval(90)
        self._reloj.timeout.connect(self._avanzar)

    def activar(self, si: bool):
        self._activa = si
        if si:
            self._reloj.start()
        else:
            self._reloj.stop()
            self._fase = 0
            self.update()

    def _avanzar(self):
        self._fase = (self._fase + 1) % len(self.ALTURAS)
        self.update()

    def paintEvent(self, evento):
        pintor = QPainter(self)
        pintor.setRenderHint(QPainter.RenderHint.Antialiasing)
        pintor.setPen(Qt.PenStyle.NoPen)
        pintor.setBrush(QColor("#ff4f2d") if self._activa else QColor(253, 251, 237, 110))
        n = len(self.ALTURAS)
        for i in range(n):
            h = self.ALTURAS[(i + self._fase) % n] if self._activa else 0.25
            alto = max(5.0, h * self.height())
            pintor.drawRoundedRect(QRectF(i * 9, (self.height() - alto) / 2, 4, alto), 2, 2)


class Microfono(QFrame):
    """Circulo de voz (colores en el .qss) con el icono de microfono dibujado encima."""

    def paintEvent(self, evento):
        super().paintEvent(evento)
        activo = self.property("activo") == "si"
        pintor = QPainter(self)
        pintor.setRenderHint(QPainter.RenderHint.Antialiasing)
        lapiz = QPen(QColor("#013a37") if activo else QColor("#fdfbed"), 3)
        lapiz.setCapStyle(Qt.PenCapStyle.RoundCap)
        pintor.setPen(lapiz)
        cx, cy = self.width() / 2, self.height() / 2 - 3
        pintor.drawRoundedRect(QRectF(cx - 8, cy - 18, 16, 24), 8, 8)
        pintor.drawArc(QRectF(cx - 15, cy - 14, 30, 30), 180 * 16, 180 * 16)
        pintor.drawLine(int(cx), int(cy + 16), int(cx), int(cy + 23))


class TemporizadorCocina(QObject):
    """Cuenta regresiva de un segundo en un segundo. No dibuja nada: solo avisa."""

    cambio = pyqtSignal()      # cada segundo y al iniciar / pausar / cancelar
    terminado = pyqtSignal()   # llego a cero

    def __init__(self, padre=None):
        super().__init__(padre)
        self.total = 0         # 0 = no hay temporizador
        self.restante = 0
        self.pausado = False
        self._reloj = QTimer(self)
        self._reloj.setInterval(1000)
        self._reloj.timeout.connect(self._tic)

    @property
    def activo(self) -> bool:
        return self.total > 0

    def iniciar(self, segundos: int):
        self.total = self.restante = segundos
        self.pausado = False
        self._reloj.start()
        self.cambio.emit()

    def pausar(self):
        if self.activo and not self.pausado:
            self.pausado = True
            self._reloj.stop()
            self.cambio.emit()

    def reanudar(self):
        if self.activo and self.pausado:
            self.pausado = False
            self._reloj.start()
            self.cambio.emit()

    def cancelar(self):
        self._reloj.stop()
        self.total = self.restante = 0
        self.pausado = False
        self.cambio.emit()

    def _tic(self):
        self.restante -= 1
        if self.restante <= 0:
            self._reloj.stop()
            self.total = self.restante = 0
            self.terminado.emit()
        self.cambio.emit()


class TarjetaReceta(QFrame):
    """Tarjeta de la lista: nombre, dificultad y tiempo."""

    def __init__(self, numero: int, receta: dict):
        super().__init__()
        self.setObjectName("tarjeta")
        self.receta = receta
        self.setProperty("seleccionada", "no")

        # Miniatura a la izquierda (si no hay foto se muestra un recuadro Moss) y el
        # texto a la derecha
        fila = QHBoxLayout(self)
        fila.setContentsMargins(12, 12, 20, 12)
        fila.setSpacing(18)

        miniatura = QLabel()
        miniatura.setObjectName("miniatura")
        miniatura.setFixedSize(TAM_MINIATURA, TAM_MINIATURA)
        foto = cargar_miniatura(receta.get("imagen"))
        if foto is not None:
            miniatura.setPixmap(foto)
        fila.addWidget(miniatura)

        capa = QVBoxLayout()
        capa.setSpacing(10)
        fila.addLayout(capa, 1)

        titulo = QLabel(f"Receta {numero}: {receta['nombre']}")
        titulo.setObjectName("tarjetaTitulo")
        titulo.setWordWrap(True)
        chip_dif = QLabel(f"Dificultad: {receta['dificultad']}")
        chip_dif.setObjectName("chipDificultad")
        chip_tiempo = QLabel(f"Tiempo: {receta['tiempo']}")
        chip_tiempo.setObjectName("chipTiempo")
        chips = QHBoxLayout()
        chips.setSpacing(10)
        chips.addWidget(chip_dif)
        chips.addWidget(chip_tiempo)
        chips.addStretch()
        capa.addStretch()
        capa.addWidget(titulo)
        capa.addLayout(chips)
        capa.addStretch()

    def seleccionar(self, si: bool):
        self.setProperty("seleccionada", "si" if si else "no")
        repintar(self)


class TarjetaPaso(QFrame):
    """Tarjeta con el texto de un paso. El paso actual se resalta con borde azul."""

    def __init__(self, numero: int, texto: str):
        super().__init__()
        self.setObjectName("tarjetaPaso")
        self.setProperty("actual", "no")
        self.numero = numero

        capa = QVBoxLayout(self)
        capa.setContentsMargins(28, 20, 28, 22)
        capa.setSpacing(8)
        self.etiqueta_numero = QLabel(f"PASO {numero}")
        self.etiqueta_numero.setObjectName("pasoNumero")
        self.etiqueta_texto = QLabel(texto)
        self.etiqueta_texto.setObjectName("pasoTexto")
        self.etiqueta_texto.setWordWrap(True)
        capa.addWidget(self.etiqueta_numero)
        capa.addWidget(self.etiqueta_texto)

    def marcar(self, si: bool):
        self.setProperty("actual", "si" if si else "no")
        self.etiqueta_numero.setText(
            f"PASO {self.numero}  ·  ESTÁS EN ESTE PASO" if si else f"PASO {self.numero}"
        )
        for widget in (self, self.etiqueta_numero, self.etiqueta_texto):
            repintar(widget)


class VistaReceta(QWidget):
    """Pantalla interior de una receta: izquierda (ingredientes y materiales), derecha (progreso y pasos)."""

    volver = pyqtSignal()
    comenzar = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.pasos = []

        raiz = QVBoxLayout(self)
        raiz.setContentsMargins(0, 0, 0, 0)
        raiz.setSpacing(0)

        # Fila fija: nombre de la receta y botones (siempre visibles al desplazarse)
        fila = QHBoxLayout()
        fila.setContentsMargins(44, 14, 44, 4)
        fila.setSpacing(14)
        self.nombre = QLabel("Receta")
        self.nombre.setObjectName("nombreReceta")
        self.boton_volver = QPushButton("←  Volver a la lista")
        self.boton_volver.setObjectName("botonVolver")
        self.boton_comenzar = QPushButton("Comenzar receta")
        self.boton_comenzar.setObjectName("botonComenzar")
        for boton in (self.boton_volver, self.boton_comenzar):
            boton.setCursor(Qt.CursorShape.PointingHandCursor)
            boton.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # no roba el teclado
        self.boton_volver.clicked.connect(self.volver)
        self.boton_comenzar.clicked.connect(self.comenzar)
        fila.addWidget(self.nombre)
        fila.addStretch()
        fila.addWidget(self.boton_volver)
        fila.addWidget(self.boton_comenzar)
        raiz.addLayout(fila)

        # Contenido en dos columnas:
        #   Izquierda (4): ingredientes y materiales extendidos
        #   Derecha (7): progreso ("5 pasos" + barra) arriba y tarjetas de pasos abajo
        cuerpo = QHBoxLayout()
        cuerpo.setContentsMargins(44, 8, 44, 20)
        cuerpo.setSpacing(24)

        self.area_info = QScrollArea()
        self.area_info.setWidgetResizable(True)
        self.area_info.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        col_der = QVBoxLayout()
        col_der.setContentsMargins(0, 0, 0, 0)
        col_der.setSpacing(8)

        fila_progreso = QHBoxLayout()
        fila_progreso.setContentsMargins(0, 2, 12, 4)
        fila_progreso.setSpacing(16)
        self.progreso_texto = QLabel("")
        self.progreso_texto.setObjectName("progresoTexto")
        self.progreso = QProgressBar()
        self.progreso.setObjectName("progreso")
        self.progreso.setTextVisible(False)
        self.progreso.setFixedHeight(16)
        fila_progreso.addWidget(self.progreso_texto)
        fila_progreso.addWidget(self.progreso, 1)
        col_der.addLayout(fila_progreso)

        self.area = QScrollArea()  # pasos
        self.area.setWidgetResizable(True)
        self.area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        col_der.addWidget(self.area, 1)

        cuerpo.addWidget(self.area_info, 4)
        cuerpo.addLayout(col_der, 7)
        raiz.addLayout(cuerpo, 1)

        # Desplazamiento suave hacia el paso actual
        self._anim_scroll = QPropertyAnimation(self.area.verticalScrollBar(), b"value", self)
        self._anim_scroll.setDuration(250)
        self._anim_scroll.setEasingCurve(QEasingCurve.Type.OutCubic)

    @staticmethod
    def _bloque(titulo: str, elementos: list, claro: bool = False) -> QFrame:
        marco = QFrame()
        marco.setObjectName("bloque")
        marco.setProperty("claro", "si" if claro else "no")
        capa = QVBoxLayout(marco)
        capa.setContentsMargins(20, 12, 20, 12)
        capa.setSpacing(4)

        etiqueta = QLabel(titulo)
        etiqueta.setObjectName("bloqueTitulo")

        lista = QLabel()
        lista.setObjectName("bloqueLista")
        lista.setTextFormat(Qt.TextFormat.RichText)
        lista.setWordWrap(True)
        items = "".join(
            f"<li style='margin-bottom:2px;'>{html.escape(texto)}</li>" for texto in elementos
        )
        lista.setText(f"<ul style='margin-left:0px; -qt-list-indent:1;'>{items}</ul>")

        capa.addWidget(etiqueta)
        capa.addWidget(lista)
        capa.addStretch()
        return marco

    def cargar(self, receta: dict):
        self.nombre.setText(f"Receta: {receta['nombre']}")
        self.boton_comenzar.setText("Comenzar receta")
        total = len(receta["pasos"])
        self.progreso.setRange(0, total)
        self.progreso.setValue(0)
        self.progreso_texto.setText(f"{total} pasos")

        # Columna izquierda: ingredientes y materiales extendidos
        info = QWidget()
        capa_info = QVBoxLayout(info)
        capa_info.setContentsMargins(0, 0, 12, 0)
        capa_info.setSpacing(12)
        capa_info.addWidget(self._bloque("Ingredientes:", receta["ingredientes"]), 1)
        capa_info.addWidget(self._bloque("Materiales:", receta["materiales"], claro=True), 1)

        # Columna derecha: pasos
        contenido = QWidget()
        capa = QVBoxLayout(contenido)
        capa.setContentsMargins(0, 0, 12, 0)
        capa.setSpacing(14)
        self.pasos = []
        for i, texto in enumerate(receta["pasos"], start=1):
            tarjeta = TarjetaPaso(i, texto)
            capa.addWidget(tarjeta)
            self.pasos.append(tarjeta)
        capa.addStretch()

        for area, nuevo in ((self.area_info, info), (self.area, contenido)):
            viejo = area.takeWidget()
            if viejo is not None:
                viejo.deleteLater()
            area.setWidget(nuevo)
            area.verticalScrollBar().setValue(0)

    def marcar_paso(self, indice: int):
        for i, tarjeta in enumerate(self.pasos):
            tarjeta.marcar(i == indice)
        if 0 <= indice < len(self.pasos):
            self.progreso.setValue(indice + 1)
            self.progreso_texto.setText(f"Paso {indice + 1} de {len(self.pasos)}")
        if 0 <= indice < len(self.pasos):
            # el paso activo cambia de tamano: se centra cuando el diseno ya se actualizo
            QTimer.singleShot(40, lambda: self._centrar_paso(indice))

    def _centrar_paso(self, indice: int):
        """Desplaza la lista de pasos para dejar el paso actual hacia el centro."""
        if not 0 <= indice < len(self.pasos):
            return
        tarjeta = self.pasos[indice]
        barra = self.area.verticalScrollBar()
        sobrante = max(0, (self.area.viewport().height() - tarjeta.height()) // 2)
        destino = max(0, min(barra.maximum(), tarjeta.y() - sobrante))
        self._anim_scroll.stop()
        self._anim_scroll.setStartValue(barra.value())
        self._anim_scroll.setEndValue(destino)
        self._anim_scroll.start()


class PanelRecetas(QFrame):
    """Panel que sube desde abajo. Tiene dos vistas: la lista y el interior de una receta."""

    def __init__(self, padre=None, narrador=None):
        super().__init__(padre)
        self.setObjectName("panel")

        self.narrador = narrador
        self.receta_actual = None
        self._escuchando = False
        self._vista = "lista"          # "lista" o "detalle"
        self._titulo_base = "Recetas"
        self.paso_actual = -1          # -1 = receta sin comenzar
        self._ultima_lectura = None    # lo ultimo que se leyo (para continuar tras una pausa)
        self.lectura_pausada = False
        self.seleccionada = 0

        raiz = QVBoxLayout(self)
        raiz.setContentsMargins(0, 0, 0, 0)
        raiz.setSpacing(0)

        # Encabezado gris: titulo, buscador y ayuda (compartido por las dos vistas)
        encabezado = QFrame()
        encabezado.setObjectName("encabezado")
        capa_enc = QVBoxLayout(encabezado)
        capa_enc.setContentsMargins(44, 30, 44, 26)
        capa_enc.setSpacing(16)

        self.titulo = QLabel("Recetas")
        self.titulo.setObjectName("titulo")
        self.busqueda = QLineEdit()
        self.busqueda.setObjectName("busqueda")
        self.busqueda.setPlaceholderText("Buscar recetas")
        # Evita que el buscador capture el teclado al abrir la app
        self.busqueda.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.onda = OndaVoz()
        self.ayuda = QLabel()
        self.ayuda.setObjectName("ayuda")
        self.ayuda.setTextFormat(Qt.TextFormat.RichText)
        self.ayuda.setWordWrap(True)

        # Hueco vacio donde se coloca la camara reducida cuando el menu esta abierto
        self.hueco_camara = QWidget()
        self.hueco_camara.setFixedSize(ANCHO_CAMARA_MINI, ALTO_CAMARA_MINI)

        fila_titulo = QHBoxLayout()
        fila_titulo.addWidget(self.titulo, 0, Qt.AlignmentFlag.AlignVCenter)
        fila_titulo.addStretch()
        fila_titulo.addWidget(self.onda, 0, Qt.AlignmentFlag.AlignVCenter)
        fila_titulo.addSpacing(18)
        fila_titulo.addWidget(self.hueco_camara)
        capa_enc.addLayout(fila_titulo)
        capa_enc.addWidget(self.busqueda)
        raiz.addWidget(encabezado)
        raiz.addWidget(self.ayuda)  # la ayuda va sobre el fondo crema, bajo el encabezado

        # Pila de vistas
        self.pila = QStackedWidget()
        raiz.addWidget(self.pila)

        # Vista 1: lista de tarjetas con desplazamiento
        contenedor = QWidget()
        capa_lista = QVBoxLayout(contenedor)
        capa_lista.setContentsMargins(44, 20, 44, 24)
        capa_lista.setSpacing(18)

        self.tarjetas = []
        for i, receta in enumerate(RECETAS, start=1):
            tarjeta = TarjetaReceta(i, receta)
            self.tarjetas.append(tarjeta)
            capa_lista.addWidget(tarjeta)
        capa_lista.addStretch()

        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        self.area.setWidget(contenedor)
        self.pila.addWidget(self.area)

        # Vista 2: interior de la receta
        self.detalle = VistaReceta()
        self.detalle.volver.connect(self.volver_lista)
        self.detalle.comenzar.connect(self.comenzar_receta)
        self.pila.addWidget(self.detalle)

        self.tarjetas[0].seleccionar(True)
        self._poner_ayuda_lista()
        self.busqueda.textChanged.connect(self.filtrar)

    # ---- Textos del encabezado ----
    def _actualizar_titulo(self):
        self.titulo.setText(
            "Escuchando instrucciones ^-^" if self._escuchando else self._titulo_base
        )

    def _poner_ayuda_lista(self):
        self.ayuda.setText(
            f"Di {comando('Buscar receta')} para buscar. "
            f"Di {comando('Ver receta')} para abrir la receta {self.seleccionada + 1}."
        )

    def poner_escuchando(self, escuchando: bool):
        self._escuchando = escuchando
        self.onda.activar(escuchando)
        self._actualizar_titulo()

    # ---- Lista ----
    def filtrar(self, texto: str):
        if self._vista == "detalle":
            self.volver_lista()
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
        if self._vista == "lista":
            self._poner_ayuda_lista()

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
        self._leer_seleccion_actual()

    # ---- Interior de la receta ----
    def ver_receta(self):
        """Abre el interior de la receta seleccionada."""
        if self._vista != "lista" or self.tarjetas[self.seleccionada].isHidden():
            return
        self.paso_actual = -1
        self.receta_actual = self.tarjetas[self.seleccionada].receta
        self.detalle.cargar(self.receta_actual)
        self.pila.setCurrentWidget(self.detalle)
        self._vista = "detalle"
        self.busqueda.hide()  # dentro de la receta no hace falta: mas espacio para los pasos
        self._titulo_base = "Receta"
        self.ayuda.setText(
            f"Di {comando('Leer ingredientes')}. "
            f"Di {comando('Comenzar receta')} para iniciar la receta {self.seleccionada + 1}."
        )
        self._actualizar_titulo()
        # lo que se leia en la lista ya no se puede continuar aqui
        self._ultima_lectura = None
        self.lectura_pausada = False
        self._decir(f"Abriendo la receta {self.seleccionada + 1}. {self.receta_actual['nombre']}")

    def volver_lista(self):
        if self._vista != "detalle":
            return
        self._detener_lectura()
        self._decir("Volviendo a la lista")
        self.pila.setCurrentWidget(self.area)
        self._vista = "lista"
        self.busqueda.show()
        self.paso_actual = -1
        self._titulo_base = "Recetas"
        self._poner_ayuda_lista()
        self._actualizar_titulo()
        self.area.ensureWidgetVisible(self.tarjetas[self.seleccionada], 0, 20)

    def comenzar_receta(self):
        """Marca el paso 1 con borde azul. Si ya estaba en curso, la reinicia."""
        if self._vista != "detalle":
            return
        self.paso_actual = 0
        self.detalle.boton_comenzar.setText("Reiniciar receta")
        self.detalle.marcar_paso(0)
        self._leer_paso_automatico("Comenzando la receta.")

    # ---- Acciones contextuales (gestos, voz y teclado) ----
    def navegar(self, paso: int):
        """Siguiente/anterior: recetas en la lista, pasos dentro de una receta."""
        if self._vista == "lista":
            self.mover_seleccion(paso)
            return
        if self.paso_actual < 0:  # receta sin comenzar: "siguiente" la comienza
            if paso > 0:
                self.comenzar_receta()
            return
        ultimo = len(self.detalle.pasos) - 1
        nuevo = max(0, min(ultimo, self.paso_actual + paso))
        cambio = nuevo != self.paso_actual
        self.paso_actual = nuevo
        self.detalle.marcar_paso(self.paso_actual)
        if cambio:
            self._leer_paso_automatico()

    def aceptar(self):
        if self._vista == "lista":
            self.ver_receta()
        elif self.paso_actual < 0:
            self.comenzar_receta()

    # ---- Lectura en voz alta ----
    def _decir(self, texto: str):
        """Confirmacion hablada de una accion."""
        if CONFIRMACIONES_HABLADAS and self.narrador is not None:
            self.narrador.leer(texto)

    def _detener_lectura(self):
        """Detiene la lectura por completo (ya no se puede continuar)."""
        self._ultima_lectura = None
        self.lectura_pausada = False
        if self.narrador is not None:
            self.narrador.detener()

    def _leer(self, textos):
        """Lee un contenido (paso, ingredientes...) y lo recuerda por si se pausa."""
        if self.narrador is None:
            return
        self._ultima_lectura = textos if isinstance(textos, list) else [textos]
        self.lectura_pausada = False
        self.narrador.leer(textos)

    def pausar_lectura(self) -> bool:
        """Calla al narrador. Devuelve True si habia algo que luego se pueda continuar."""
        if self.narrador is not None:
            self.narrador.detener()
        self.lectura_pausada = self._ultima_lectura is not None
        return self.lectura_pausada

    def continuar_lectura(self, avisos=None) -> bool:
        """Vuelve a leer, desde el inicio, lo que se estaba leyendo al pausar."""
        if not self.lectura_pausada or self.narrador is None:
            return False
        self.lectura_pausada = False
        previos = list(avisos or [])
        if CONFIRMACIONES_HABLADAS:
            previos.append("Continuando.")
        self.narrador.leer(previos + self._ultima_lectura)
        return True

    def _texto_paso(self, indice: int) -> str:
        return f"Paso {indice + 1}. {self.receta_actual['pasos'][indice]}"

    def _leer_paso_automatico(self, prefijo: str = ""):
        if self.narrador is None or not self.receta_actual:
            return
        if LEER_PASOS_AUTOMATICO:
            avisos = [prefijo] if prefijo and CONFIRMACIONES_HABLADAS else []
            self.narrador.leer(avisos + [self._texto_paso(self.paso_actual)])
            self._ultima_lectura = [self._texto_paso(self.paso_actual)]
            self.lectura_pausada = False
        elif prefijo:
            self._decir(prefijo)

    def leer_ingredientes(self):
        if self._vista == "detalle" and self.narrador is not None:
            self._leer(["Ingredientes."] + self.receta_actual["ingredientes"])

    def leer_materiales(self):
        if self._vista == "detalle" and self.narrador is not None:
            self._leer(["Materiales."] + self.receta_actual["materiales"])

    def leer_paso(self):
        """Lee el paso actual. Si la receta aun no comienza, la comienza."""
        if self._vista != "detalle" or self.narrador is None:
            return
        if self.paso_actual < 0:
            self.comenzar_receta()  # ya lee el paso 1 si LEER_PASOS_AUTOMATICO esta activo
            if LEER_PASOS_AUTOMATICO:
                return
        self._leer(self._texto_paso(self.paso_actual))

    def _texto_resumen_receta(self, receta: dict, numero: int | None = None) -> str:
        prefijo = f"Opción {numero}. " if numero is not None else ""
        return (
            f"{prefijo}{receta['nombre']}, dificultad {receta['dificultad']}, "
            f"tiempo {receta['tiempo']}."
        )

    def leer_opciones_recetas(self):
        """Lee la opción marcada por defecto al abrir el menú."""
        if not LEER_OPCIONES_AL_ABRIR or self.narrador is None or self._vista != "lista":
            return

        visibles = self._indices_visibles()
        if not visibles:
            self.narrador.leer("Menú abierto. No hay recetas que coincidan con la búsqueda.")
            return

        pos_actual = visibles.index(self.seleccionada) if self.seleccionada in visibles else 0
        receta_actual = self.tarjetas[visibles[pos_actual]].receta

        fragmentos = [
            f"Menú de recetas. Tienes {len(visibles)} opciones.",
            self._texto_resumen_receta(receta_actual, pos_actual + 1),
            "Di siguiente receta, anterior receta, o ver receta para elegir.",
        ]
        print("DEBUG fragmentos:", fragmentos)
        self._leer(fragmentos)

    def _leer_seleccion_actual(self):
        """Lee la receta seleccionada al cambiar de opción en la lista."""
        if not LEER_SELECCION_LISTA or self.narrador is None or self._vista != "lista":
            return
        visibles = self._indices_visibles()
        if not visibles or self.seleccionada not in visibles:
            return
        posicion = visibles.index(self.seleccionada) + 1
        receta = self.tarjetas[self.seleccionada].receta
        self._leer(self._texto_resumen_receta(receta, posicion))

    def buscar_por_voz(self, consulta: str):
        """Aplica un texto de búsqueda recibido por voz y filtra la lista."""
        texto = " ".join(consulta.strip().lower().split())
        prefijos = (
            "buscas una receta de ",
            "buscas receta de ",
            "buscar una receta de ",
            "buscar receta de ",
            "quiero una receta de ",
            "quiero receta de ",
            "buscas ",
            "buscar ",
            "quiero ",
            "receta de ",
        )
        for prefijo in prefijos:
            if texto.startswith(prefijo):
                texto = texto[len(prefijo):].strip()
                break

        if not texto:
            if self.narrador is not None:
                self.narrador.leer("No alcancé a escuchar el nombre de la receta.")
            return

        if self._vista == "detalle":
            self.volver_lista()
        self.busqueda.setText(texto)
        visibles = self._indices_visibles()
        if self.narrador is not None:
            if visibles:
                self.narrador.leer(f"Buscando {texto}. {len(visibles)} coincidencias.")
            else:
                self.narrador.leer(f"Buscando {texto}. No encontré recetas con ese nombre.")

    def limpiar_busqueda(self):
        """Limpia el cuadro de búsqueda y muestra todas las recetas."""
        if self._vista == "detalle":
            self.volver_lista()
        self.busqueda.clear()
        if self.narrador is not None:
            self.narrador.leer("Búsqueda limpiada.")

    def saludar(self):
        if self.narrador is not None:
            self.narrador.leer("Buenos días, ¿qué vamos a cocinar hoy?.")

# --------------------------------------------------------------------------
# Hilos: gestos y voz
# --------------------------------------------------------------------------
class ConfirmadorGestos:
    """Decide cuando un gesto cuenta como hecho, mirando los ultimos cuadros.

    Cada gesto se dispara una vez por "presencia": para volver a dispararse la mano
    tiene que salir del gesto (desaparecer de la ventana). Respeta ENFRIAMIENTO.
    """

    def __init__(self):
        self.recientes = deque(maxlen=VENTANA_GESTOS)
        self.disparados = set()
        self.ultimo_disparo = {}

    def procesar(self, gesto: str, ahora: float):
        """Recibe el gesto visto en este cuadro; devuelve el gesto confirmado o None."""
        self.recientes.append(gesto)
        self.disparados = {g for g in self.disparados if g in self.recientes}
        for candidato in set(self.recientes):
            if candidato == "None" or candidato in self.disparados:
                continue
            if self.recientes.count(candidato) < CUADROS_GESTO.get(candidato, CUADROS_GESTO_DEFECTO):
                continue
            if ahora - self.ultimo_disparo.get(candidato, -1e9) <= ENFRIAMIENTO:
                continue  # sigue en la ventana: se dispara en cuanto termine el enfriamiento
            self.ultimo_disparo[candidato] = ahora
            self.disparados.add(candidato)
            return candidato
        return None


class HiloGestos(QThread):
    frame = pyqtSignal(QImage)
    gesto_actual = pyqtSignal(str)       # cambia cuando cambia el gesto visto
    gesto_confirmado = pyqtSignal(str)   # se mantuvo varios cuadros seguidos
    error = pyqtSignal(str)

    # True mientras la ventana no haya pintado el ultimo cuadro enviado. Si la interfaz va
    # mas lenta que la camara, se saltan cuadros en vez de acumularlos: asi un gesto
    # confirmado no se queda esperando detras de una cola de imagenes.
    _frame_pendiente = False

    def liberar_frame(self):
        self._frame_pendiente = False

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
        previo = "None"
        confirmador = ConfirmadorGestos()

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
                        minimo = CONFIANZA_GESTO.get(categoria.category_name, CONFIANZA_MINIMA)
                        if categoria.score >= minimo:
                            gesto = categoria.category_name
                        alto, ancho = rgb.shape[:2]
                        for punto in resultado.hand_landmarks[0]:
                            cv2.circle(rgb, (int(punto.x * ancho), int(punto.y * alto)),
                                       4, (0, 255, 0), -1)

                    # El HUD muestra el gesto visto en cada cuadro; la confirmacion mira varios
                    if gesto != previo:
                        previo = gesto
                        self.gesto_actual.emit(gesto)
                    confirmado = confirmador.procesar(gesto, time.monotonic())
                    if confirmado:
                        self.gesto_confirmado.emit(confirmado)

                    if not self._frame_pendiente:
                        self._frame_pendiente = True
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
    texto_busqueda = pyqtSignal(str)  # nombre o termino dictado para filtrar recetas
    error = pyqtSignal(str)

    def __init__(self, padre=None):
        super().__init__(padre)
        self._esperando_busqueda_hasta = 0.0
        self._solicitar_reset_busqueda = False

    def solicitar_busqueda(self, segundos: float = 6.0):
        """Activa una ventana de escucha libre para dictar el nombre de una receta."""
        self._esperando_busqueda_hasta = time.monotonic() + segundos
        self._solicitar_reset_busqueda = True

    def run(self):
        try:
            SetLogLevel(-1)  # silencia los mensajes internos de Vosk
            modelo = Model(str(buscar_modelo_vosk()))

            # Dos reconocedores cerrados:
            #   rec_clave: solo conoce la palabra clave (modo espera, siempre activo)
            #   rec_cmd:   solo conoce los comandos (modo activo, unos segundos)
            rec_clave = KaldiRecognizer(
                modelo, 16000, json.dumps([PALABRA_CLAVE, "[unk]"], ensure_ascii=False)
            )
            rec_cmd = KaldiRecognizer(
                modelo, 16000, json.dumps(list(COMANDOS_VOZ) + ["[unk]"], ensure_ascii=False)
            )
            # Reconocedor abierto para escuchar el nombre de la receta al buscar
            rec_busqueda = KaldiRecognizer(modelo, 16000)

            audio = queue.Queue()

            def callback(datos, frames, tiempo, estado_audio):
                audio.put(bytes(datos))

            activo = False
            activo_hasta = 0.0
            buscando = False

            with sd.RawInputStream(
                samplerate=16000, blocksize=4000, dtype="int16", channels=1, callback=callback
            ):
                while not self.isInterruptionRequested():
                    if self._solicitar_reset_busqueda:
                        rec_busqueda.Reset()
                        self._solicitar_reset_busqueda = False
                        buscando = True

                    try:
                        datos = audio.get(timeout=0.2)
                    except queue.Empty:
                        datos = None

                    ahora = time.monotonic()

                    # 1. MODO BUSQUEDA LIBRE: escuchar el nombre de la receta
                    if ahora < self._esperando_busqueda_hasta:
                        if datos is not None and rec_busqueda.AcceptWaveform(datos):
                            texto = json.loads(rec_busqueda.Result()).get("text", "").strip()
                            if texto:
                                self._esperando_busqueda_hasta = 0.0
                                buscando = False
                                rec_clave.Reset()
                                self.texto_busqueda.emit(texto)
                        continue
                    elif buscando:
                        # Se acabo el tiempo de busqueda: toma lo que haya quedado en FinalResult
                        final_texto = json.loads(rec_busqueda.FinalResult()).get("text", "").strip()
                        rec_busqueda.Reset()
                        buscando = False
                        rec_clave.Reset()
                        self.texto_busqueda.emit(final_texto)
                        continue

                    if datos is None:
                        continue

                    # 2. MODO ACTIVO: buscar un comando cerrado
                    if ahora < activo_hasta:
                        if rec_cmd.AcceptWaveform(datos):
                            texto = json.loads(rec_cmd.Result()).get("text", "").strip()
                            if texto in COMANDOS_VOZ:
                                self.comando.emit(COMANDOS_VOZ[texto], texto)
                                activo, activo_hasta = False, 0.0
                                self.estado.emit("espera")
                                rec_clave.Reset()
                    else:
                        # 3. MODO ESPERA: solo la palabra clave
                        if activo:  # se acabo el tiempo sin comando
                            activo = False
                            self.estado.emit("espera")
                            rec_clave.Reset()

                        if rec_clave.AcceptWaveform(datos):
                            texto = json.loads(rec_clave.Result()).get("text", "")
                        else:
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

        # Fondo Moss oscuro: es lo que se ve detras del panel cuando la camara se reduce
        self.setAutoFillBackground(True)
        paleta = self.palette()
        paleta.setColor(QPalette.ColorRole.Window, QColor("#013a37"))
        self.setPalette(paleta)

        # Orden de creacion = orden de apilamiento (el panel queda encima de todo)
        self.video = VideoWidget(self)

        self.hud = QLabel("Gesto: None\nÚltimo: -", self)
        self.hud.setObjectName("hud")

        self.circulo = Microfono(self)
        self.circulo.setObjectName("circulo")
        self.circulo.setFixedSize(76, 76)
        self.circulo.setProperty("activo", "no")

        self.etiqueta_voz = QLabel(f'Di "{PALABRA_CLAVE}"', self)
        self.etiqueta_voz.setObjectName("etiquetaVoz")
        self.etiqueta_voz.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.narrador = Narrador()
        self.panel = PanelRecetas(self, self.narrador)

        # Temporizador: pastilla en la franja superior y aviso grande al terminar
        # (se crean despues del panel para quedar encima de el)
        self.cronometro = TemporizadorCocina(self)
        self.cronometro.cambio.connect(self._actualizar_temporizador)
        self.cronometro.terminado.connect(self._al_terminar_temporizador)
        self.pildora = QLabel("", self)
        self.pildora.setObjectName("pildoraTimer")
        self.pildora.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pildora.setMinimumWidth(340)
        self.pildora.hide()
        self.aviso = QLabel("¡Tiempo terminado!", self)
        self.aviso.setObjectName("avisoTiempo")
        self.aviso.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.aviso.hide()
        self._alarma_activa = False
        self._tics_alarma = 0
        self._efecto_alarma = None
        if QSoundEffect is not None and SONIDO_ALARMA.exists():
            self._efecto_alarma = QSoundEffect(self)
            self._efecto_alarma.setSource(QUrl.fromLocalFile(str(SONIDO_ALARMA)))
            self._efecto_alarma.setVolume(VOLUMEN_ALARMA)
        self._parpadeo = QTimer(self)
        self._parpadeo.setInterval(500)
        self._parpadeo.timeout.connect(self._parpadear)

        # Animacion de desplazamiento del panel
        self.abierto = False
        self.animacion = QPropertyAnimation(self.panel, b"pos", self)
        self.animacion.setDuration(DURACION_ANIMACION_MS)

        # La camara pasa de pantalla completa a una ventanita en el encabezado y regresa
        self.anim_video = QPropertyAnimation(self.video, b"geometry", self)
        self.anim_video.setDuration(DURACION_ANIMACION_MS)
        self.anim_video.finished.connect(self._ajustar_video)

        self._gesto_texto = "None"
        self._ultimo = "-"

        # Hilos
        self.hilo_gestos = HiloGestos()
        self.hilo_gestos.frame.connect(self.al_frame)
        self.hilo_gestos.gesto_actual.connect(self.al_gesto_actual)
        self.hilo_gestos.gesto_confirmado.connect(self.al_gesto_confirmado)
        self.hilo_gestos.error.connect(self.al_error)

        self.hilo_voz = HiloVoz()
        self.hilo_voz.estado.connect(self.al_estado_voz)
        self.hilo_voz.comando.connect(self.al_comando_voz)
        self.hilo_voz.error.connect(self.al_error)

        self.hilo_gestos.start()
        self.hilo_voz.start()

        self.hilo_voz.texto_busqueda.connect(self.al_texto_busqueda_voz)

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
        self._animar_video(abrir)
        if abrir:
            print("DEBUG: abriendo panel")
            self.panel.leer_opciones_recetas()

    # ---- Camara: pantalla completa (menu cerrado) o ventanita en el encabezado (abierto) ----
    def _rect_video(self, abierto: bool) -> QRect:
        if not abierto:
            return QRect(0, 0, self.width(), self.height())
        self.panel.layout().activate()
        hueco = self.panel.hueco_camara
        origen = hueco.mapTo(self.panel, QPoint(0, 0))
        return QRect(QPoint(self._x_panel(), self._y_panel(True)) + origen, hueco.size())

    def _ajustar_video(self):
        if self.anim_video.state() != QPropertyAnimation.State.Running:
            self.video.setGeometry(self._rect_video(self.abierto))

    def _animar_video(self, abrir: bool):
        self.anim_video.stop()
        self.video.poner_modo_mini(abrir)
        if abrir:
            self.video.raise_()  # sobre el panel, para verse dentro del encabezado
            if self.pildora.isVisible():
                self.pildora.raise_()
            if self.aviso.isVisible():
                self.aviso.raise_()
        else:
            self.video.lower()   # detras del panel: este baja y deja ver la camara crecer
        self.anim_video.setStartValue(self.video.geometry())
        self.anim_video.setEndValue(self._rect_video(abrir))
        self.anim_video.setEasingCurve(
            QEasingCurve.Type.OutCubic if abrir else QEasingCurve.Type.InCubic
        )
        self.anim_video.start()

    def resizeEvent(self, evento):
        super().resizeEvent(evento)
        ancho, alto = self.width(), self.height()
        self.panel.resize(int(ancho * ANCHO_PANEL), int(alto * ALTO_PANEL))
        if self.animacion.state() != QPropertyAnimation.State.Running:
            self.panel.move(self._x_panel(), self._y_panel(self.abierto))
        self._ajustar_video()
        self.circulo.move((ancho - self.circulo.width()) // 2, alto - 150)
        self._centrar_etiqueta()
        self.hud.move(20, 20)
        self.hud.adjustSize()
        self._colocar_pildora()
        self._colocar_aviso()

    def _centrar_etiqueta(self):
        """La etiqueta de voz es una pastilla centrada, no una barra de lado a lado."""
        self.etiqueta_voz.adjustSize()
        self.etiqueta_voz.move(
            (self.width() - self.etiqueta_voz.width()) // 2, self.height() - 66
        )

    def _colocar_pildora(self):
        """La pastilla del temporizador va centrada en la franja libre sobre el panel."""
        self.pildora.adjustSize()
        franja = int(self.height() * (1 - ALTO_PANEL))
        y = max(6, (franja - self.pildora.height()) // 2)
        self.pildora.move((self.width() - self.pildora.width()) // 2, y)

    def _colocar_aviso(self):
        self.aviso.adjustSize()
        self.aviso.move(
            (self.width() - self.aviso.width()) // 2,
            (self.height() - self.aviso.height()) // 2,
        )

    # ---- Temporizador y pausa ----
    def _decir(self, texto: str):
        """Confirmacion hablada de una accion."""
        if CONFIRMACIONES_HABLADAS:
            self.narrador.leer(texto)

    def iniciar_temporizador(self, segundos: int):
        self.cronometro.iniciar(segundos)
        self._decir(f"Temporizador de {formato_hablado(segundos)} iniciado")

    def cancelar_temporizador(self):
        if self.cronometro.activo:
            self.cronometro.cancelar()
            self._decir("Temporizador cancelado")

    def en_pausa(self) -> bool:
        return self.cronometro.pausado or self.panel.lectura_pausada

    def pausar(self, si: bool):
        """Pausa: calla la lectura y pausa el temporizador. Con False continua ambos."""
        c = self.cronometro
        if si:
            lectura = self.panel.pausar_lectura()
            if c.activo and not c.pausado:
                c.pausar()
                self._decir("Temporizador en pausa")
            elif lectura:
                self._decir("Lectura en pausa")
            return
        avisos = []
        if c.activo and c.pausado:
            c.reanudar()
            if CONFIRMACIONES_HABLADAS:
                avisos.append("Temporizador reanudado")
        if not self.panel.continuar_lectura(avisos) and avisos:
            self.narrador.leer(avisos)

    def _actualizar_temporizador(self):
        c = self.cronometro
        if self._alarma_activa:
            self.pildora.setText("TIEMPO TERMINADO")
            estado = "alarma"
        elif c.activo:
            etiqueta = "EN PAUSA" if c.pausado else "TEMPORIZADOR"
            self.pildora.setText(f"{etiqueta}   {formato_tiempo(c.restante)}")
            estado = "pausa" if c.pausado else "corriendo"
        else:
            self.pildora.hide()
            return
        self.pildora.setProperty("estado", estado)
        repintar(self.pildora)
        self.pildora.show()
        self._colocar_pildora()
        self.pildora.raise_()

    def _al_terminar_temporizador(self):
        """Alerta visual (aviso + pastilla parpadeando) y sonora (pitidos + voz)."""
        self._alarma_activa = True
        self._tics_alarma = 0
        self.aviso.show()
        self._colocar_aviso()
        self.aviso.raise_()
        self._parpadeo.start()
        self._actualizar_temporizador()
        self._sonar_alarma()
        self._decir("El temporizador ha terminado")

    def _parpadear(self):
        destello = "no" if self.aviso.property("destello") == "si" else "si"
        for widget in (self.aviso, self.pildora):
            widget.setProperty("destello", destello)
            repintar(widget)
        self._tics_alarma += 1
        # el sonido se repite cada 2 segundos (cada 4 cambios) durante SEGUNDOS_ALARMA
        if self._tics_alarma % 4 == 0 and self._tics_alarma <= SEGUNDOS_ALARMA * 2:
            self._sonar_alarma()

    def _sonar_alarma(self):
        if self._efecto_alarma is not None:
            self._efecto_alarma.play()
        else:
            QApplication.beep()

    def _apagar_alarma(self):
        if not self._alarma_activa:
            return
        self._alarma_activa = False
        self._parpadeo.stop()
        if self._efecto_alarma is not None:
            self._efecto_alarma.stop()
        self.aviso.hide()
        self._actualizar_temporizador()

    # ---- Eventos ----
    def ejecutar(self, accion: str, origen: str, detalle: str):
        self._apagar_alarma()  # cualquier gesto, voz o tecla silencia la alarma
        # Las acciones del contenido solo se aplican con el menu abierto
        if accion == "abrir_menu":
            self._mover_panel(True)
        elif accion == "cerrar_menu":
            self.panel._detener_lectura()
            if self.abierto:
                self._decir("Cerrando recetas")
            self._mover_panel(False)
        elif accion == "subir":
            if not self.abierto:
                self._mover_panel(True)
            else:
                self.panel.volver_lista()
        elif accion == "siguiente" and self.abierto:
            self.panel.navegar(+1)
        elif accion == "anterior" and self.abierto:
            self.panel.navegar(-1)
        elif accion == "aceptar" and self.en_pausa():
            self.pausar(False)  # palma abierta: continuar lo que estaba en pausa
        elif accion == "aceptar" and self.abierto:
            self.panel.aceptar()
        elif accion == "ver_receta" and self.abierto:
            self.panel.ver_receta()
        elif accion == "comenzar_receta" and self.abierto:
            self.panel.comenzar_receta()
        elif accion == "volver" and self.abierto:
            self.panel.volver_lista()
        elif accion == "leer_ingredientes" and self.abierto:
            self.panel.leer_ingredientes()
        elif accion == "leer_materiales" and self.abierto:
            self.panel.leer_materiales()
        elif accion == "leer_paso" and self.abierto:
            self.panel.leer_paso()
        elif accion == "detener_lectura":
            self.panel._detener_lectura()
        elif accion.startswith("temporizador:"):
            self.iniciar_temporizador(int(accion.split(":")[1]))
        elif accion == "cancelar_temporizador":
            self.cancelar_temporizador()
        elif accion == "pausar":
            self.pausar(True)
        elif accion == "reanudar":
            self.pausar(False)
        elif accion == "alternar_pausa":
            # puno cerrado: si hay algo en pausa (lectura o temporizador) lo continua;
            # si no, pausa
            self.pausar(not self.en_pausa())
        elif accion == "salir":
            self.close()
        elif accion == "buscar_receta":
            self._mover_panel(True)
            if self.narrador is not None:
                self.narrador.leer("¿Qué receta buscas?")
                self.hilo_voz.solicitar_busqueda(6.0)
        elif accion == "limpiar_busqueda" and self.abierto:
            self.panel.limpiar_busqueda()
        self._ultimo = f"{origen}: {detalle}"
        self._actualizar_hud()

    def _actualizar_hud(self):
        c = self.cronometro
        if c.activo:
            temp = ("pausa " if c.pausado else "corriendo ") + formato_tiempo(c.restante)
        else:
            temp = "-"
        lectura = "en pausa" if self.panel.lectura_pausada else "-"
        self.hud.setText(
            f"Gesto: {self._gesto_texto}\nÚltimo: {self._ultimo}\n"
            f"Temporizador: {temp}\nLectura: {lectura}"
        )
        self.hud.adjustSize()

    def al_frame(self, imagen: QImage):
        self.video.poner_imagen(imagen)
        self.hilo_gestos.liberar_frame()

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
        self._centrar_etiqueta()
        self.panel.poner_escuchando(activo)

    def al_error(self, mensaje: str):
        print(mensaje)
        self._ultimo = mensaje
        self._actualizar_hud()

    def al_texto_busqueda_voz(self, texto: str):
        self._mover_panel(True)
        self.panel.buscar_por_voz(texto)
        self._ultimo = f"voz búsqueda: {texto}"
        self._actualizar_hud()

    def keyPressEvent(self, evento):
        tecla = evento.key()
        if tecla in (Qt.Key.Key_Q, Qt.Key.Key_Escape):
            self.close()
        elif tecla == Qt.Key.Key_M:  # atajos de prueba
            self._mover_panel(not self.abierto)
        elif tecla in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.ejecutar("aceptar", "teclado", "Enter")
        elif tecla == Qt.Key.Key_Backspace:
            self.ejecutar("volver", "teclado", "Retroceso")
        elif tecla == Qt.Key.Key_Down:
            self.ejecutar("siguiente", "teclado", "Flecha abajo")
        elif tecla == Qt.Key.Key_Up:
            self.ejecutar("anterior", "teclado", "Flecha arriba")
        elif tecla == Qt.Key.Key_T:
            self.ejecutar("temporizador:30", "teclado", "T")
        elif tecla == Qt.Key.Key_P:
            self.ejecutar("alternar_pausa", "teclado", "P")
        else:
            super().keyPressEvent(evento)

    def closeEvent(self, evento):
        self.narrador.detener()
        for hilo in (self.hilo_gestos, self.hilo_voz):
            hilo.requestInterruption()
        for hilo in (self.hilo_gestos, self.hilo_voz):
            hilo.wait(3000)
        super().closeEvent(evento)


def main():
    app = QApplication(sys.argv)
    estilo_qss = BASE / "estilos.qss"
    if estilo_qss.exists():
        app.setStyleSheet(cargar_estilo(estilo_qss))
    ventana = Ventana()
    ventana.showFullScreen()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()