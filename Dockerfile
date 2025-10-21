# 1️⃣ Imagen base: Python 3.11 slim con Debian bullseye (más estable)
FROM python:3.11-slim-bullseye

# 2️⃣ Variables de entorno
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# 3️⃣ Instalar dependencias del sistema
RUN apt-get update && apt-get install -y \
    git \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libfontconfig1 \
    libfreetype6 \
    libharfbuzz0b \
    && rm -rf /var/lib/apt/lists/*

# 4️⃣ Crear directorio de la app
WORKDIR /app

# 5️⃣ Copiar archivos del proyecto
COPY . /app

# 6️⃣ Instalar dependencias de Python
RUN pip install --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# 7️⃣ Exponer puerto donde corre Flask
EXPOSE 5000

# 8️⃣ Comando para iniciar la app
CMD ["python", "app.py"]