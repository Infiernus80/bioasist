# 🕒 CHECADOR con Reconocimiento Facial

Este proyecto es un sistema de checador de asistencia utilizando **Python** y **reconocimiento facial**.

## 🚀 Características

- Registro y verificación de personas mediante reconocimiento facial.
- Almacenamiento de rostros en un archivo `.pkl`.
- Integración con voz (ejemplo `voz.mp3`).
- Gestión sencilla de dependencias con `requirements.txt`.

## 📂 Estructura del proyecto

```
CHECADOR/
│-- .venv/              # Entorno virtual (ignorado en Git)
│-- .gitignore          # Archivos y carpetas ignorados
│-- face_check_app.py   # Script principal del checador
│-- face_db.pkl         # Base de datos de rostros (ignorada en Git)
│-- requirements.txt    # Dependencias del proyecto
│-- voz.mp3             # Archivo de audio de ejemplo (ignorado en Git)
```

## ⚙️ Instalación

1. Clona este repositorio:

   ```bash
   git clone https://github.com/usuario/checador.git
   cd checador
   ```

2. Crea un entorno virtual e instálalo:

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Linux / Mac
   .venv\Scripts\activate     # Windows
   ```

3. Instala las dependencias:
   ```bash
   pip install -r requirements.txt
   ```

## ▶️ Uso

Ejecuta el script principal:

```bash
python face_check_app.py
```

## 🛠 Tecnologías usadas

- Python 3.x
- OpenCV
- Librerías de Machine Learning (dependencias en `requirements.txt`)

## 📌 Notas

- El archivo `face_db.pkl` y `voz.mp3` están ignorados en el repositorio por motivos de privacidad/tamaño.
- Si quieres incluir tus propios datos de entrenamiento, reemplázalos en tu entorno local.

---

✍️ Autor: Erick Sandoval
