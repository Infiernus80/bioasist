import sys
import os
import cv2
import pickle
import numpy as np
from datetime import datetime
from threading import Lock, Thread
import tempfile

from PyQt5 import QtCore, QtGui, QtWidgets
from insightface.app import FaceAnalysis

from gtts import gTTS
import pygame

DB_FILE = "face_db.pkl"

# ------------------- DB helpers -------------------
def load_db():
    if os.path.exists(DB_FILE):
        with open(DB_FILE, "rb") as f:
            return pickle.load(f)
    return {}

def save_db(db):
    with open(DB_FILE, "wb") as f:
        pickle.dump(db, f)

# ------------------- InsightFace -------------------
insight_app = FaceAnalysis(providers=['CPUExecutionProvider'])
insight_app.prepare(ctx_id=0, det_size=(320, 320))  # más ligero

def encode_face(image):
    faces = insight_app.get(image)
    if not faces:
        return None
    return faces[0].normed_embedding

def find_best_match(db, embedding, threshold=0.55):
    if not db:
        return (None, None)
    names = list(db.keys())
    known = np.array([db[n] for n in names])
    dists = np.linalg.norm(known - embedding, axis=1)
    idx = np.argmin(dists)
    if dists[idx] <= threshold:
        return (names[idx], float(dists[idx]))
    return (None, float(dists[idx]))

# ------------------- Voz en hilo separado -------------------
def speak(text):
    def _play():
        try:
            tts = gTTS(text=text, lang="es")
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
            filename = tmp.name
            tts.save(filename)
            tmp.close()

            pygame.mixer.init()
            pygame.mixer.music.load(filename)
            pygame.mixer.music.play()

            # esperar sin bloquear UI
            while pygame.mixer.music.get_busy():
                pygame.time.wait(100)

            pygame.mixer.quit()
            os.remove(filename)
        except Exception as e:
            print("Error en TTS:", e)

    Thread(target=_play, daemon=True).start()

# ------------------- Video Thread -------------------
class VideoThread(QtCore.QThread):
    frame_signal = QtCore.pyqtSignal(np.ndarray)

    def __init__(self, source=0):
        super().__init__()
        self.source = source
        self._run = True
        self.vcap = None

    def run(self):
        self.vcap = cv2.VideoCapture(self.source)
        if not self.vcap.isOpened():
            return
        while self._run:
            ret, frame = self.vcap.read()
            if not ret:
                break
            self.frame_signal.emit(frame)
            self.msleep(30)
        self.vcap.release()

    def stop(self):
        self._run = False
        self.wait()

# ------------------- Reconocimiento -------------------
class Recognizer(QtCore.QThread):
    result_signal = QtCore.pyqtSignal(str, float)

    def __init__(self, db):
        super().__init__()
        self.db = db
        self.frame = None
        self.lock = Lock()
        self._run = True

    def run(self):
        while self._run:
            frame = None
            with self.lock:
                if self.frame is not None:
                    frame = self.frame.copy()
                    self.frame = None
            if frame is not None:
                emb = encode_face(frame)
                if emb is None:
                    self.result_signal.emit("", -1)
                else:
                    name, dist = find_best_match(self.db, emb)
                    if name:
                        self.result_signal.emit(name, dist)
                    else:
                        self.result_signal.emit("?", dist)
            self.msleep(200)

    def update_frame(self, frame):
        with self.lock:
            self.frame = frame

    def stop(self):
        self._run = False
        self.wait()

# ------------------- Ventana Principal -------------------
class MainWindow(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Checador Facial — Salvapantallas con voz")
        self.setGeometry(100, 100, 900, 600)

        self.video_label = QtWidgets.QLabel()
        self.video_label.setFixedSize(800, 450)
        self.log = QtWidgets.QTextEdit()
        self.log.setFixedHeight(150)
        self.log.setReadOnly(True)

        layout = QtWidgets.QVBoxLayout()
        layout.addWidget(self.video_label)
        layout.addWidget(self.log)
        self.setLayout(layout)

        self.thread = VideoThread(source=0)
        self.thread.frame_signal.connect(self.on_frame)
        self.thread.start()

        self.db = load_db()

        self.recognizer = Recognizer(self.db)
        self.recognizer.result_signal.connect(self.on_result)
        self.recognizer.start()

        self.current_frame = None
        self.last_state = None

    def log_msg(self, text):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log.append(f"[{ts}] {text}")

    @QtCore.pyqtSlot(np.ndarray)
    def on_frame(self, frame):
        self.current_frame = frame
        self.recognizer.update_frame(frame)

        if self.last_state != "clock":
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]
            qimg = QtGui.QImage(img.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
            p = qimg.scaled(self.video_label.width(), self.video_label.height(), QtCore.Qt.KeepAspectRatio)
            self.video_label.setPixmap(QtGui.QPixmap.fromImage(p))

    @QtCore.pyqtSlot(str, float)
    def on_result(self, name, dist):
        if name == "":
            self.show_clock()
            self.last_state = "clock"
            return

        if name == "?":
            if self.last_state != "denied":
                self.log_msg("❌ Acceso denegado")
                speak("Acceso denegado")
                self.last_state = "denied"
        else:
            if self.last_state != f"ok-{name}":
                self.log_msg(f"✅ Acceso permitido para {name}")
                speak(f"Acceso permitido para {name}")
                self.last_state = f"ok-{name}"

    def show_clock(self):
        now = datetime.now().strftime("%H:%M:%S")
        pixmap = QtGui.QPixmap(self.video_label.size())
        pixmap.fill(QtCore.Qt.black)
        painter = QtGui.QPainter(pixmap)
        painter.setPen(QtGui.QColor("lime"))
        font = QtGui.QFont("Arial", 60, QtGui.QFont.Bold)
        painter.setFont(font)
        rect = pixmap.rect()
        painter.drawText(rect, QtCore.Qt.AlignCenter, now)
        painter.end()
        self.video_label.setPixmap(pixmap)

# ------------------- Main -------------------
def main():
    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
