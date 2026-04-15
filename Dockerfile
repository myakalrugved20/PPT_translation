FROM python:3.12-slim

# System deps: LibreOffice for slide thumbnail rendering, poppler for pdf2image,
# build tools for wheels that may need compiling.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libreoffice-core libreoffice-impress \
        poppler-utils \
        libgl1 libglib2.0-0 \
        fontconfig \
        build-essential \
        libjpeg-dev zlib1g-dev libpng-dev libtiff-dev libwebp-dev libopenjp2-7-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first so Docker layer cache survives source edits.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# App code
COPY . .

ENV PYTHONUNBUFFERED=1 \
    PORT=8000 \
    CUDA_VISIBLE_DEVICES=""

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
