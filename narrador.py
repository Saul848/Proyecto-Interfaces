"""
Lectura en voz alta con las voces de Windows (SAPI5) a traves de comtypes.
Funciona sin internet. Usa la misma voz que pyttsx3, pero llamando a SAPI directamente
porque permite interrumpir la lectura sin dejar el motor mudo.

Uso:
    narrador = Narrador()
    narrador.leer("Hola")                    # un texto
    narrador.leer(["Uno.", "Dos.", "Tres."]) # varios fragmentos, uno tras otro
    narrador.detener()                       # corta la lectura actual y descarta lo pendiente

Todo el trabajo con SAPI ocurre en un hilo propio (COM exige usar el objeto siempre
desde el hilo que lo creo), asi que la interfaz nunca se congela.

Prueba aislada (lee una frase, la interrumpe y lee otra):  python narrador.py
"""

import queue
import re
import threading

VELOCIDAD = -1   # de -10 (muy lenta) a 10 (muy rapida); 0 es la normal
VOLUMEN = 100    # de 0 a 100

# Banderas de SAPI para SpVoice.Speak
_ASINCRONO = 1   # SVSFlagsAsync: regresa de inmediato y habla en segundo plano
_PURGAR = 2      # SVSFPurgeBeforeSpeak: corta lo que suene y vacia la cola de SAPI

# Ajustes para que la voz lea bien cantidades y unidades
_SUSTITUCIONES = [
    (re.compile(r"\b1/2\b"), "media"),
    (re.compile(r"\b1/4\b"), "un cuarto"),
    (re.compile(r"\b3/4\b"), "tres cuartos"),
    (re.compile(r"(\d+)\s?°\s?C\b"), r"\1 grados"),
    (re.compile(r"(\d+)\s?kg\b"), r"\1 kilos"),
    (re.compile(r"(\d+)\s?g\b"), r"\1 gramos"),
    (re.compile(r"(\d+)\s?ml\b"), r"\1 mililitros"),
]


def preparar_texto(texto: str) -> str:
    for patron, reemplazo in _SUSTITUCIONES:
        texto = patron.sub(reemplazo, texto)
    return texto


class Narrador:
    def __init__(self):
        self._cola = queue.Queue()  # ordenes para el hilo: ("leer", lista), ("detener", None), ...
        self._hilo = threading.Thread(target=self._bucle, daemon=True, name="narrador")
        self._hilo.start()

    # ---- API publica ----
    def leer(self, texto_o_lista):
        """Corta lo que se este leyendo y lee el texto (o la lista de fragmentos)."""
        fragmentos = [texto_o_lista] if isinstance(texto_o_lista, str) else list(texto_o_lista)
        self._cola.put(("leer", fragmentos))

    def detener(self):
        self._cola.put(("detener", None))

    def esperar(self):
        """Bloquea hasta que termine la lectura (util para pruebas)."""
        hecho = threading.Event()
        self._cola.put(("esperar", hecho))
        hecho.wait()

    # ---- Internos ----
    @staticmethod
    def _configurar(voz):
        voz.Rate = VELOCIDAD
        voz.Volume = VOLUMEN
        # Elige la primera voz en espanol que haya instalada
        voces = voz.GetVoices()
        for i in range(voces.Count):
            descripcion = voces.Item(i).GetDescription().lower()
            if "spanish" in descripcion or "español" in descripcion:
                voz.Voice = voces.Item(i)
                return
        print("Narrador: no encontre una voz en espanol; se usara la voz por defecto de Windows")

    @staticmethod
    def _hablar(voz, fragmentos):
        # El primer fragmento corta lo que estuviera sonando; los demas quedan en la
        # cola de SAPI y se leen uno tras otro.
        for i, fragmento in enumerate(fragmentos):
            bandera = _ASINCRONO | (_PURGAR if i == 0 else 0)
            voz.Speak(preparar_texto(fragmento), bandera)

    def _bucle(self):
        try:
            import comtypes.client  # al importarlo en este hilo, COM queda iniciado aqui

            voz = comtypes.client.CreateObject("SAPI.SpVoice")
            self._configurar(voz)
        except Exception as e:  # noqa: BLE001
            print(f"Narrador: no se pudo iniciar la voz ({e})")
            while True:  # descarta las ordenes para que esperar() no se quede bloqueado
                comando, datos = self._cola.get()
                if comando == "esperar":
                    datos.set()

        while True:
            comando, datos = self._cola.get()
            try:
                if comando == "leer":
                    self._hablar(voz, datos)
                elif comando == "detener":
                    voz.Speak("", _ASINCRONO | _PURGAR)
                elif comando == "esperar":
                    voz.WaitUntilDone(120000)
            except Exception as e:  # noqa: BLE001
                print(f"Narrador: error al leer ({e})")
            finally:
                if comando == "esperar":
                    datos.set()


if __name__ == "__main__":
    import time

    narrador = Narrador()
    narrador.leer("Prueba de voz. Esta es una frase larga que voy a interrumpir a la mitad.")
    time.sleep(2.5)
    narrador.leer(
        "Interrumpida. Esta segunda frase se debe escuchar completa: "
        "1/2 taza de crema, 500 g de tomates verdes y 200 °C de horno."
    )
    narrador.esperar()