import os
import queue
import re
import select
import subprocess
import threading
import time
import json
from contextlib import asynccontextmanager
from pathlib import Path
import platform

import cv2
import numpy as np
from fastapi import File, FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

from detector import PlateDetector, draw_detection
from ocr import TextRecognizer
from utils import (
    load_plate_registry,
    normalize_plate,
    save_plate_registry,
    validate_plate,
    normalize_ocr,
    validate_plate_strict,
)

last_success_time = 0

BASE_DIR = Path(__file__).resolve().parent
DEBUG_LOG_PATH = Path('/Users/yerassyl/Desktop/study/vision/project/.cursor/debug-f90ce0.log')
DEBUG_RUN_ID = os.getenv('DEBUG_RUN_ID', f'run-{int(time.time())}')

CAMERA_INDEX = int(os.getenv('CAMERA_INDEX', '1'))
MAX_CAMERA_INDEX = 5
CAMERA_INDEXES_ENV = os.getenv('CAMERA_INDEXES', '')
PREFER_IPHONE_CAMERA = os.getenv('PREFER_IPHONE_CAMERA', 'true').lower() in ('1', 'true', 'yes')
STRICT_IPHONE_ONLY = os.getenv('STRICT_IPHONE_ONLY', 'true').lower() in ('1', 'true', 'yes')
IPHONE_CAMERA_FALLBACK_INDEXES_ENV = os.getenv('IPHONE_CAMERA_FALLBACK_INDEXES', '1,2')
DEFAULT_CAMERA_CAPTURE_BACKEND = 'ffmpeg' if platform.system() == "Darwin" and STRICT_IPHONE_ONLY else 'opencv'
CAMERA_CAPTURE_BACKEND = os.getenv('CAMERA_CAPTURE_BACKEND', DEFAULT_CAMERA_CAPTURE_BACKEND).lower()
FRAME_WIDTH = int(os.getenv('CAPTURE_WIDTH', '960'))
FRAME_HEIGHT = int(os.getenv('CAPTURE_HEIGHT', '540'))
FFMPEG_INPUT_PIXEL_FORMAT = os.getenv('FFMPEG_INPUT_PIXEL_FORMAT', 'nv12')
FFMPEG_READ_TIMEOUT = float(os.getenv('FFMPEG_READ_TIMEOUT', '5.0'))
JPEG_QUALITY = 80
PROCESS_EVERY_N_FRAMES = int(os.getenv('PROCESS_EVERY_N_FRAMES', '5'))
USE_BACKEND_CAMERA = os.getenv('USE_BACKEND_CAMERA', 'false').lower() in ('1', 'true', 'yes')
_weights_env = os.getenv(
    'YOLO_WEIGHTS',
    (
        'runs/detect/yolov11_license_plate/weights/best.pt,'
        'runs/detect/lp_ultra_fast/weights/best.pt,'
        'runs/detect/ufpr_transfer/weights/best.pt'
    ),
)
_weights_path = Path(_weights_env)
if ',' in _weights_env:
    YOLO_WEIGHTS = ','.join(
        str(Path(item.strip()) if Path(item.strip()).is_absolute() else (BASE_DIR / item.strip()).resolve())
        for item in _weights_env.split(',')
        if item.strip()
    )
else:
    YOLO_WEIGHTS = str(_weights_path if _weights_path.is_absolute() else (BASE_DIR / _weights_path).resolve())
USE_GPU = os.getenv('USE_GPU', 'false').lower() in ('1', 'true', 'yes')
MODEL_DEVICE = 'gpu' if USE_GPU else 'cpu'
DETECTION_IMAGE_SIZE = int(os.getenv('DETECTION_IMAGE_SIZE', '960'))
DETECTION_CONFIDENCE = float(os.getenv('DETECTION_CONFIDENCE', '0.15'))
DETECTION_IOU = float(os.getenv('DETECTION_IOU', '0.45'))


def debug_log(hypothesis_id: str, location: str, message: str, data: dict):
    payload = {
        "sessionId": "f90ce0",
        "runId": DEBUG_RUN_ID,
        "hypothesisId": hypothesis_id,
        "location": location,
        "message": message,
        "data": data,
        "timestamp": int(time.time() * 1000),
    }
    try:
        with DEBUG_LOG_PATH.open('a', encoding='utf-8') as log_file:
            log_file.write(json.dumps(payload, ensure_ascii=False) + '\n')
    except OSError:
        pass


def check_in_database(plate: str) -> bool:
    registry = load_plate_registry()
    return any(p['plate'] == plate for p in registry)


def _read_exact_from_pipe(pipe, byte_count, timeout=3.0):
    chunks = []
    remaining = byte_count
    deadline = time.time() + timeout

    while remaining > 0:
        wait_time = max(0, deadline - time.time())
        if wait_time == 0:
            return None

        readable, _, _ = select.select([pipe], [], [], wait_time)
        if not readable:
            return None

        chunk = os.read(pipe.fileno(), remaining)
        if not chunk:
            return None

        chunks.append(chunk)
        remaining -= len(chunk)

    return b''.join(chunks)


class FFmpegCamera:
    def __init__(self, index):
        self.index = index
        self.width = FRAME_WIDTH
        self.height = FRAME_HEIGHT
        self.process = None
        self.buffer = bytearray()
        self._start()

    def _start(self):
        command = [
            'ffmpeg',
            '-nostdin',
            '-hide_banner',
            '-loglevel',
            'warning',
            '-fflags',
            'nobuffer',
            '-flags',
            'low_delay',
            '-f',
            'avfoundation',
            '-framerate',
            '30',
            '-pixel_format',
            FFMPEG_INPUT_PIXEL_FORMAT,
            '-i',
            f'{self.index}:none',
            '-an',
            '-sn',
            '-dn',
            '-vf',
            f'scale={self.width}:{self.height}',
            '-q:v',
            '5',
            '-f',
            'mjpeg',
            'pipe:1',
        ]
        try:
            self.process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
        except (FileNotFoundError, OSError):
            self.process = None

    def isOpened(self):
        return self.process is not None and self.process.poll() is None

    def read(self):
        if not self.isOpened() or self.process.stdout is None:
            self._print_stderr()
            return False, None

        jpeg_frame = self._read_jpeg_frame(timeout=FFMPEG_READ_TIMEOUT)
        if jpeg_frame is None:
            self._print_stderr()
            return False, None

        frame = cv2.imdecode(np.frombuffer(jpeg_frame, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return False, None

        return True, frame

    def _read_jpeg_frame(self, timeout):
        deadline = time.time() + timeout

        while time.time() < deadline:
            start = self.buffer.find(b'\xff\xd8')
            end = self.buffer.find(b'\xff\xd9', start + 2 if start != -1 else 0)
            if start != -1 and end != -1:
                frame = bytes(self.buffer[start:end + 2])
                del self.buffer[:end + 2]
                return frame

            wait_time = max(0, deadline - time.time())
            readable, _, _ = select.select([self.process.stdout], [], [], wait_time)
            if not readable:
                return None

            chunk = os.read(self.process.stdout.fileno(), 65536)
            if not chunk:
                return None

            self.buffer.extend(chunk)
            if len(self.buffer) > 5_000_000:
                start = self.buffer.rfind(b'\xff\xd8')
                self.buffer = self.buffer[start:] if start != -1 else bytearray()

    def _print_stderr(self):
        if self.process is None or self.process.stderr is None:
            return

        try:
            readable, _, _ = select.select([self.process.stderr], [], [], 0)
            if not readable:
                return
            message = os.read(self.process.stderr.fileno(), 4096).decode('utf-8', errors='replace').strip()
        except OSError:
            return

        if message:
            print(f'ffmpeg camera {self.index}: {message}', flush=True)

    def set(self, *_args):
        return True

    def release(self):
        if self.process is None:
            return
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process = None


def open_camera(index):
    if platform.system() == "Darwin" and CAMERA_CAPTURE_BACKEND == 'ffmpeg':
        camera = FFmpegCamera(index)
    elif platform.system() == "Darwin":
        camera = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    else:
        camera = cv2.VideoCapture(index)

    if not camera.isOpened():
        camera.release()
        return None

    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    camera.set(cv2.CAP_PROP_FPS, 30)
    return camera


def _parse_camera_indexes(raw_value):
    values = []
    for raw in raw_value.split(','):
        raw = raw.strip()
        if not raw:
            continue
        try:
            values.append(int(raw))
        except ValueError:
            continue
    return list(dict.fromkeys(values))


def _camera_indices(preferred_index=CAMERA_INDEX, max_index=MAX_CAMERA_INDEX):
    # region agent log
    debug_log(
        "H1",
        "main.py:_camera_indices",
        "camera env settings",
        {
            "CAMERA_INDEX": CAMERA_INDEX,
            "MAX_CAMERA_INDEX": MAX_CAMERA_INDEX,
            "CAMERA_INDEXES_ENV": CAMERA_INDEXES_ENV,
            "PREFER_IPHONE_CAMERA": PREFER_IPHONE_CAMERA,
            "STRICT_IPHONE_ONLY": STRICT_IPHONE_ONLY,
            "IPHONE_CAMERA_FALLBACK_INDEXES_ENV": IPHONE_CAMERA_FALLBACK_INDEXES_ENV,
            "CAMERA_CAPTURE_BACKEND": CAMERA_CAPTURE_BACKEND,
        },
    )
    # endregion
    if CAMERA_INDEXES_ENV.strip():
        values = _parse_camera_indexes(CAMERA_INDEXES_ENV)
        if values:
            return values

    # For macOS Continuity Camera, index 1 is often iPhone and index 0 is built-in webcam.
    ordered = [preferred_index] + [i for i in range(max_index) if i != preferred_index]
    return list(dict.fromkeys(ordered))


def _mac_avfoundation_video_devices():
    if platform.system() != "Darwin":
        return []

    command = ['ffmpeg', '-f', 'avfoundation', '-list_devices', 'true', '-i', '']
    try:
        process = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, OSError):
        return []

    output = (process.stderr or '') + '\n' + (process.stdout or '')
    devices = []
    in_video_section = False

    for line in output.splitlines():
        if 'AVFoundation video devices' in line:
            in_video_section = True
            continue
        if 'AVFoundation audio devices' in line:
            in_video_section = False
            continue
        if not in_video_section:
            continue

        match = re.search(r'\[(\d+)\]\s+(.+)$', line)
        if not match:
            continue

        index = int(match.group(1))
        name = match.group(2).strip()
        devices.append((index, name))

    return devices


def _mac_system_profiler_video_devices(max_index=MAX_CAMERA_INDEX):
    if platform.system() != "Darwin":
        return []

    try:
        process = subprocess.run(
            ['system_profiler', 'SPCameraDataType'],
            check=False,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, OSError):
        return []

    output = (process.stdout or '').strip()
    if not output:
        return []

    names = []
    for line in output.splitlines():
        stripped = line.strip()
        if not stripped or stripped.endswith(':'):
            continue
        if stripped.startswith('Model ID:') or stripped.startswith('Unique ID:'):
            continue
        if stripped not in names:
            names.append(stripped)

    return [(idx, name) for idx, name in enumerate(names[:max_index])]


def _mac_video_devices():
    devices = _mac_avfoundation_video_devices()
    # region agent log
    debug_log(
        "H2",
        "main.py:_mac_video_devices",
        "avfoundation devices detected",
        {"devices": devices},
    )
    # endregion
    if devices:
        return devices
    fallback = _mac_system_profiler_video_devices()
    # region agent log
    debug_log(
        "H2",
        "main.py:_mac_video_devices",
        "system_profiler fallback devices",
        {"devices": fallback},
    )
    # endregion
    return fallback


def _prioritize_iphone_indices(indices):
    if platform.system() != "Darwin" or not PREFER_IPHONE_CAMERA:
        return indices

    devices = _mac_video_devices()
    if not devices:
        if STRICT_IPHONE_ONLY:
            fallback = _parse_camera_indexes(IPHONE_CAMERA_FALLBACK_INDEXES_ENV)
            ordered = [index for index in fallback if index in indices] or fallback
            print(
                'STRICT_IPHONE_ONLY is enabled, but macOS did not list video devices. '
                f'Trying iPhone fallback indexes only: {ordered}',
                flush=True,
            )
            debug_log(
                "H3",
                "main.py:_prioritize_iphone_indices",
                "using strict iphone fallback indexes",
                {
                    "input_indices": indices,
                    "fallback_indexes": fallback,
                    "ordered": ordered,
                },
            )
            return ordered
        return indices

    iphone_names = ('iphone', 'continuity')
    iphone_first = []
    rest = []

    for index, name in devices:
        lowered = name.lower()
        if index not in indices:
            continue
        if any(token in lowered for token in iphone_names):
            iphone_first.append(index)
        else:
            rest.append(index)

    ordered = iphone_first if STRICT_IPHONE_ONLY else (iphone_first + rest)
    # region agent log
    debug_log(
        "H3",
        "main.py:_prioritize_iphone_indices",
        "camera prioritization result",
        {
            "input_indices": indices,
            "devices": devices,
            "iphone_first": iphone_first,
            "rest": rest,
            "ordered": ordered,
        },
    )
    # endregion
    if ordered:
        print(f'Available video devices: {devices}', flush=True)
        print(f'Prioritized camera indices: {ordered}', flush=True)
        return ordered

    if STRICT_IPHONE_ONLY:
        print('STRICT_IPHONE_ONLY is enabled, but iPhone/Continuity camera was not found.', flush=True)
        return []

    return indices


def find_working_camera(preferred_index=CAMERA_INDEX, max_index=MAX_CAMERA_INDEX):
    indices = _camera_indices(preferred_index, max_index)
    indices = _prioritize_iphone_indices(indices)
    # region agent log
    debug_log(
        "H4",
        "main.py:find_working_camera",
        "searching for working camera",
        {"indices": indices},
    )
    # endregion

    for index in indices:
        camera = open_camera(index)
        if camera is None:
            # region agent log
            debug_log(
                "H4",
                "main.py:find_working_camera",
                "camera open failed",
                {"index": index},
            )
            # endregion
            continue

        ok, _ = camera.read()
        if ok:
            # region agent log
            debug_log(
                "H5",
                "main.py:find_working_camera",
                "camera selected",
                {"index": index},
            )
            # endregion
            return camera, index

        camera.release()

    return None, None


def camera_name_by_index(index):
    if index is None or platform.system() != "Darwin":
        return None

    for device_index, device_name in _mac_video_devices():
        if device_index == index:
            return device_name

    return None

latest_frame = None
latest_detections = []
latest_detection_label = ''
latest_result = {"plate": "", "status": "waiting", "confidence": 0.0}
latest_frame_number = 0
latest_frame_time = 0.0
latest_motion_score = 0.0
active_camera_index = None
active_camera_name = None
stream_probe_logged = False
frame_lock = threading.Lock()
result_lock = threading.Lock()
registry_lock = threading.Lock()
stop_event = threading.Event()
processing_queue = queue.Queue(maxsize=1)
plate_registry = load_plate_registry()

detector = PlateDetector(
    weights=YOLO_WEIGHTS,
    device=MODEL_DEVICE,
    image_size=DETECTION_IMAGE_SIZE,
    conf=DETECTION_CONFIDENCE,
    iou=DETECTION_IOU,
)
recognizer = TextRecognizer(langs=['en'], gpu=USE_GPU)


def put_latest_for_processing(frame, frame_number):
    if processing_queue.full():
        try:
            processing_queue.get_nowait()
        except queue.Empty:
            pass

    try:
        processing_queue.put_nowait((frame.copy(), frame_number))
    except queue.Full:
        pass


def capture_loop():
    global latest_frame, latest_detections, latest_frame_number, latest_frame_time, latest_motion_score
    global active_camera_index, active_camera_name, stream_probe_logged

    while not stop_event.is_set():
        camera, camera_index = find_working_camera()
        if camera is None:
            print(
                f'No working camera found on indexes {indices_to_try()}. Retrying...',
                flush=True,
            )
            time.sleep(1)
            continue

        print(f'Using camera index {camera_index}', flush=True)
        active_camera_index = camera_index
        active_camera_name = camera_name_by_index(camera_index)
        stream_probe_logged = False
        # region agent log
        debug_log(
            "H6",
            "main.py:capture_loop",
            "capture loop selected camera",
            {"camera_index": camera_index, "camera_name": active_camera_name},
        )
        # endregion
        frame_number = 0
        read_failures = 0
        previous_motion_frame = None

        while not stop_event.is_set():
            ok, frame = camera.read()

            if not ok:
                read_failures += 1
                if read_failures >= 5:
                    print(
                        f'Camera index {camera_index} stopped producing frames, re-detecting...',
                        flush=True,
                    )
                    break
                time.sleep(0.05)
                continue

            read_failures = 0
            frame_number += 1
            motion_frame = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
            motion_frame = cv2.cvtColor(motion_frame, cv2.COLOR_BGR2GRAY)
            motion_score = 0.0
            if previous_motion_frame is not None:
                motion_score = float(
                    cv2.absdiff(motion_frame, previous_motion_frame).mean()
                )
            previous_motion_frame = motion_frame

            with frame_lock:
                latest_frame = frame
                latest_frame_number = frame_number
                latest_frame_time = time.time()
                latest_motion_score = motion_score

            if frame_number % PROCESS_EVERY_N_FRAMES == 0:
                put_latest_for_processing(frame, frame_number)

        print(f'Camera index {camera_index} disconnected, re-detecting...', flush=True)
        # region agent log
        debug_log(
            "H8",
            "main.py:capture_loop",
            "camera disconnected",
            {"camera_index": camera_index},
        )
        # endregion
        camera.release()

        with frame_lock:
            latest_frame = None
            latest_detections = []
            latest_motion_score = 0.0


def indices_to_try():
    indices = _camera_indices(CAMERA_INDEX, MAX_CAMERA_INDEX)
    return _prioritize_iphone_indices(indices)


def process_frame(frame):
    detections = detector.detect(frame)
    print(f"Total detections: {len(detections)}")
    best_plate = ''
    best_confidence = 0.0
    best_label = ''
    text = ''

    for detection in detections:
        x1, y1, x2, y2 = padded_box(frame, detection, padding_ratio=0.25)
        cropped = frame[y1:y2, x1:x2]

        raw_text = recognizer.recognize_plate(cropped)
        print("RAW OCR:", repr(raw_text))
        text = normalize_ocr(raw_text)

        if text:
            text = normalize_ocr(text)

        print("NORMALIZED:", repr(text), "LEN:", len(text), "VALID:", validate_plate_strict(text))

        label = text if text else detection['class_name']

        score = detection['confidence']

        if text and validate_plate_strict(text):
            score *= 1.5  # усиливаем валидные номера

        if text and score > best_confidence:
            best_plate = text
            best_confidence = score
            best_label = text
        elif not best_label:
            best_label = detection['class_name']

        detection['label'] = label

    if best_plate:
        in_db = check_in_database(best_plate)
        return detections, {
            'plate': best_plate,
            'status': 'success' if in_db else 'not_found',
            'confidence': round(best_confidence, 2),
            'in_database': in_db,
            'updated_at': time.time(),
        }

    print("RAW OCR:", text)

    status = 'no_plate_detected' if not detections else 'ocr_failed'
    return detections, {
        'plate': '',
        'status': status,
        'confidence': 0.0,
        'in_database': False,
        'updated_at': time.time(),
    }


def padded_box(frame, detection, padding_ratio=0.2):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = detection['x1'], detection['y1'], detection['x2'], detection['y2']
    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)
    pad_x = int(box_w * padding_ratio)
    pad_y = int(box_h * padding_ratio)
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(width, x2 + pad_x),
        min(height, y2 + pad_y),
    )


def processing_loop():
    global latest_result, latest_detections, last_success_time

    while not stop_event.is_set():
        try:
            frame, frame_number = processing_queue.get(timeout=0.2)
        except queue.Empty:
            continue

        detections, result = process_frame(frame)

        with frame_lock:
            latest_detections = detections

        if result['status'] == 'success':
            last_success_time = time.time()
            with result_lock:
                latest_result = result
        elif time.time() - last_success_time > 10:
            with result_lock:
                latest_result = result


def start_workers():
    stop_event.clear()
    threads = [threading.Thread(target=processing_loop, name="plate-processing", daemon=True)]

    if USE_BACKEND_CAMERA:
        threads.insert(0, threading.Thread(target=capture_loop, name="camera-capture", daemon=True))
    else:
        print('Backend camera capture disabled. Browser camera mode is active.', flush=True)

    for thread in threads:
        thread.start()

    return threads


@asynccontextmanager
async def lifespan(_app):
    threads = start_workers()
    yield
    stop_event.set()

    for thread in threads:
        thread.join(timeout=1)


app = FastAPI(title="License Plate Detection API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "https://localhost:5173",
        "http://localhost:5174",
        "https://localhost:5174",
        "http://127.0.0.1:5173",
        "https://127.0.0.1:5173",
        "http://127.0.0.1:5174",
        "https://127.0.0.1:5174",
    ],
    allow_origin_regex=(
        r"https?://(localhost|127\.0\.0\.1):\d+"
        r"|https?://192\.168\.\d+\.\d+:\d+"
        r"|https?://10\.\d+\.\d+\.\d+:\d+"
        r"|https?://172\.(1[6-9]|2\d|3[0-1])\.\d+\.\d+:\d+"
    ),
    allow_methods=["*"],
    allow_headers=["*"],
)


class PlateRecord(BaseModel):
    plate: str
    owner: str


@app.get("/")
def health_check():
    # region agent log
    debug_log(
        "H7",
        "main.py:health_check",
        "health endpoint called",
        {
            "active_camera_index": active_camera_index,
            "active_camera_name": active_camera_name,
            "run_id": DEBUG_RUN_ID,
        },
    )
    # endregion
    return {
        "status": "ok",
        "run_id": DEBUG_RUN_ID,
        "active_camera_index": active_camera_index,
        "active_camera_name": active_camera_name,
        "camera_capture_backend": CAMERA_CAPTURE_BACKEND,
    }


@app.get("/result")
def get_result():
    with result_lock:
        return latest_result.copy()


@app.post("/analyze_frame")
async def analyze_frame(file: UploadFile = File(...)):
    global latest_frame, latest_detections, latest_result, last_success_time
    global latest_frame_number, latest_frame_time, latest_motion_score
    global active_camera_index, active_camera_name

    image_bytes = await file.read()
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image frame.")

    with frame_lock:
        previous_frame = latest_frame
        latest_frame = frame
        latest_frame_number += 1
        latest_frame_time = time.time()
        active_camera_index = "browser"
        active_camera_name = "Browser camera"

        if previous_frame is not None:
            previous_small = cv2.resize(previous_frame, (160, 90), interpolation=cv2.INTER_AREA)
            current_small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
            previous_gray = cv2.cvtColor(previous_small, cv2.COLOR_BGR2GRAY)
            current_gray = cv2.cvtColor(current_small, cv2.COLOR_BGR2GRAY)
            latest_motion_score = float(cv2.absdiff(current_gray, previous_gray).mean())
        else:
            latest_motion_score = 0.0

        frame_number = latest_frame_number

    detections, result = process_frame(frame)

    with frame_lock:
        latest_detections = detections

    if result['status'] == 'success':
        last_success_time = time.time()
        with result_lock:
            latest_result = result
    elif time.time() - last_success_time > 10:
        with result_lock:
            latest_result = result

    return {
        "status": "accepted",
        "frame_number": frame_number,
        "motion_score": round(latest_motion_score, 2),
        "detections": detections,
        "result": result,
    }


@app.get("/camera_status")
def camera_status():
    with frame_lock:
        has_frame = latest_frame is not None
        frame_shape = list(latest_frame.shape) if latest_frame is not None else None
        frame_number = latest_frame_number
        frame_age = time.time() - latest_frame_time if latest_frame_time else None
        motion_score = latest_motion_score

    return {
        "active_camera_index": active_camera_index,
        "active_camera_name": active_camera_name,
        "camera_capture_backend": CAMERA_CAPTURE_BACKEND,
        "has_frame": has_frame,
        "frame_number": frame_number,
        "frame_age_seconds": round(frame_age, 2) if frame_age is not None else None,
        "frame_shape": frame_shape,
        "motion_score": round(motion_score, 2),
    }


@app.get("/snapshot")
def snapshot():
    with frame_lock:
        frame = latest_frame.copy() if latest_frame is not None else None
        detections = list(latest_detections)
        frame_number = latest_frame_number
        frame_age = time.time() - latest_frame_time if latest_frame_time else None
        motion_score = latest_motion_score

    if frame is None:
        raise HTTPException(status_code=503, detail="Camera frame is not available yet.")

    if detections:
        for detection in detections:
            draw_detection(frame, detection, detection.get('label', ''))

    overlay_text = (
        f"{DEBUG_RUN_ID} | cam={active_camera_index} | frame={frame_number} | "
        f"age={frame_age:.2f}s | motion={motion_score:.2f} | {active_camera_name or 'unknown'}"
    )
    cv2.putText(
        frame,
        overlay_text,
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2,
        lineType=cv2.LINE_AA,
    )

    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode camera frame.")

    return Response(
        content=encoded.tobytes(),
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
            "X-Frame-Number": str(frame_number),
        },
    )


@app.get("/plates")
def list_plates():
    with registry_lock:
        return list(plate_registry)


@app.post("/plates")
def create_plate(record: PlateRecord):
    plate = normalize_plate(record.plate)
    owner = record.owner.strip()

    if not validate_plate(plate):
        raise HTTPException(
            status_code=400,
            detail='Plate must be in format 422AKZ12 (3 digits, 3 uppercase letters, 2 digits).',
        )

    if not owner:
        raise HTTPException(status_code=400, detail='Owner name is required.')

    with registry_lock:
        if any(item['plate'] == plate for item in plate_registry):
            raise HTTPException(status_code=409, detail='Plate already exists.')

        new_record = {'plate': plate, 'owner': owner}
        plate_registry.append(new_record)
        save_plate_registry(plate_registry)

    return new_record


@app.delete("/plates/{plate}")
def delete_plate(plate: str):
    normalized_plate = normalize_plate(plate)

    with registry_lock:
        for index, item in enumerate(plate_registry):
            if item['plate'] == normalized_plate:
                removed = plate_registry.pop(index)
                save_plate_registry(plate_registry)
                return removed

    raise HTTPException(status_code=404, detail='Plate not found.')


def mjpeg_generator():
    global stream_probe_logged
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]

    while not stop_event.is_set():
        with frame_lock:
            frame = None
            if latest_frame is not None:
                frame = latest_frame.copy()
            detections = list(latest_detections)

        if frame is None:
            time.sleep(0.05)
            continue

        if detections:
            annotated = frame.copy()
            for detection in detections:
                draw_detection(annotated, detection, detection.get('label', ''))
            frame = annotated

        # region agent log
        # Runtime visual probe: stamp selected camera identity on streamed frame.
        overlay_text = f"{DEBUG_RUN_ID} | cam={active_camera_index} | {active_camera_name or 'unknown'}"
        cv2.putText(
            frame,
            overlay_text,
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            lineType=cv2.LINE_AA,
        )
        # endregion

        ok, encoded = cv2.imencode(".jpg", frame, encode_params)
        if not ok:
            continue

        if not stream_probe_logged:
            stream_probe_logged = True
            # region agent log
            debug_log(
                "H7",
                "main.py:mjpeg_generator",
                "first stream frame details",
                {
                    "active_camera_index": active_camera_index,
                    "active_camera_name": active_camera_name,
                    "frame_shape": list(frame.shape),
                    "jpeg_bytes": int(encoded.size),
                },
            )
            # endregion

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + encoded.tobytes()
            + b"\r\n"
        )

        time.sleep(0.01)


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(
        mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host=host, port=port, reload=False)
