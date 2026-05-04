# License Plate Detection With Continuity Camera

FastAPI + OpenCV backend that reads the system webcam with `cv2.VideoCapture(0)`, streams MJPEG video to a React frontend, and exposes the latest license plate detection result.

**✨ Model Status:** Дообучена на датасете UFPR-ALPR с точностью 96.57% (Precision) и 92.11% (Recall)

## Folder Structure

```text
project/
  backend/
    main.py
    train.py
    detector.py
    ocr.py
    test_model.py                    # Для тестирования модели
    convert_ufpr_to_yolo.py          # Конвертация датасета
    requirements.txt
    README_UFPR_MODEL.md             # Инструкция для новой модели
    runs/
      detect/
        ufpr_transfer/              # Дообученная модель (НОВАЯ)
          weights/
            best.pt                 # Используется по умолчанию
    UFPR-ALPR dataset/              # Датасет для дообучения
    ufpr/                           # Конвертированный датасет
  frontend/
    index.html
    package.json
    vite.config.js
    src/
      App.jsx
      main.jsx
      styles.css
  README.md
```

## 🚀 Быстрый старт

### 1. Backend (дообученная модель)

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Запустить с дообученной UFPR моделью (по умолчанию)
python main.py

# Или с явным указанием весов
export YOLO_WEIGHTS='runs/detect/ufpr_transfer/weights/best.pt'
python main.py
```

API:

```text
GET /video_feed  MJPEG webcam stream with bounding boxes
GET /result      latest detection JSON
GET /            health check
GET /plates      list saved plates
POST /plates     create plate-owner pairs
DELETE /plates/{plate}  delete a plate
```

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

If you want to use a custom YOLO model, set:

```bash
export YOLO_WEIGHTS=/path/to/your_weights.pt
```

To force CPU only:

```bash
export USE_GPU=false
```

To change frame skip interval:

```bash
export PROCESS_EVERY_N_FRAMES=5
```

If another process is using the port:

```bash
lsof -ti tcp:8000 | xargs kill -9
```

## Frontend

Install and run:

```bash
cd frontend
npm install
npm run dev -- --host 0.0.0.0 --port 5173 --strictPort
```

Open:

```text
http://localhost:5173
```

The frontend shows:

- live MJPEG video from `http://localhost:8000/video_feed`
- latest result from `http://localhost:8000/result`, polled every 500ms

## Continuity Camera

1. Connect the iPhone as a macOS Continuity Camera.
2. Make sure macOS sees it as the active/default camera.
3. Start the backend.
4. Start the frontend.
5. Open `http://localhost:5173`.

The backend now tries the configured camera index first and falls back to other local camera devices automatically.

If you still want to force a specific camera, set the environment variable or change `CAMERA_INDEX` in `backend/main.py`:

```bash
CAMERA_CAPTURE_BACKEND=ffmpeg CAMERA_INDEXES=1 STRICT_IPHONE_ONLY=true python main.py
```

Try `1`, `2`, etc. depending on how macOS orders camera devices.

With `STRICT_IPHONE_ONLY=true`, the backend will not fall back to the MacBook camera. On macOS this uses `ffmpeg` capture by default so the selected index matches the AVFoundation device list printed at startup. If macOS cannot list the camera names, it tries only `IPHONE_CAMERA_FALLBACK_INDEXES` (`1,2` by default).

If your backend uses HTTPS, the frontend now uses the page protocol to choose the API URL automatically, so `http://localhost:8000` and `https://localhost:8000` both work correctly.

## Training YOLOv11 License Plate Model

This project can use custom license-plate weights with `YOLO_WEIGHTS`.

1. Prepare the dataset in YOLO format.
2. Place images and labels in `backend/data/images/train` and `backend/data/images/val`.
3. Update `backend/data_license_plate.yaml` if your dataset paths differ.

Example training command:

```bash
cd backend
source .venv/bin/activate
python3 train.py \
  --weights yolov8n.pt \
  --data data_license_plate.yaml \
  --epochs 300 \
  --imgsz 640 \
  --batch 16 \
  --device 0 \
  --name yolov11_license_plate
```

If you already have a trained YOLOv11 plate model, use it directly:

```bash
export YOLO_WEIGHTS=./yolov11x-license-plate.pt
.venv/bin/python3 -m uvicorn main:app --host 0.0.0.0 --port 8000
```

### License Reminder
The YOLOv11 license plate weights are AGPLv3. If you deploy a service with these weights, you should comply with AGPLv3 and provide source code and proper attribution.
# Plate_NUmber_Detection
