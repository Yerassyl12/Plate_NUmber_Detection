import cv2
import easyocr
import numpy as np
import re
from typing import Optional


class TextRecognizer:
    def __init__(self, langs=None, gpu: bool = False, min_confidence: float = 0.05):
        self.langs = langs or ['en']
        self.gpu = gpu
        self.min_confidence = min_confidence
        self.reader = easyocr.Reader(self.langs, gpu=self.gpu, verbose=False)

    def recognize_plate(self, image: np.ndarray) -> Optional[str]:
        if image is None or image.size == 0:
            return None

        candidates = self._preprocess_candidates(image)
        results = []
        for candidate in candidates:
            try:
                results.extend(
                    self.reader.readtext(
                        candidate,
                        detail=1,
                        paragraph=False,
                        allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
                        text_threshold=0.25,
                        low_text=0.2,
                        link_threshold=0.2,
                        width_ths=0.9,
                        mag_ratio=2.0,
                    )
                )
            except Exception:
                continue

        if not results:
            return None

        valid_results = []
        for _bbox, text, conf in results:
            cleaned = re.sub(r'[^A-Z0-9]', '', text.upper())
            if cleaned and float(conf) >= self.min_confidence:
                valid_results.append((cleaned, float(conf)))

        line_text = self._join_results_left_to_right(results)
        if line_text:
            valid_results.append((line_text, 1.0))

        if not valid_results:
            return None

        valid_results.sort(
            key=lambda x: (
                len(x[0]) in (7, 8, 10),
                len(x[0]) == 8,
                x[1],
                len(x[0]),
            ),
            reverse=True,
        )
        return valid_results[0][0]

    def _join_results_left_to_right(self, results):
        pieces = []
        for bbox, text, conf in results:
            cleaned = re.sub(r'[^A-Z0-9]', '', text.upper())
            if not cleaned or float(conf) < self.min_confidence:
                continue

            try:
                center_x = sum(point[0] for point in bbox) / len(bbox)
            except Exception:
                center_x = len(pieces)
            pieces.append((center_x, cleaned))

        if not pieces:
            return ''

        return ''.join(piece for _center_x, piece in sorted(pieces))

    def _preprocess_candidates(self, image: np.ndarray):
        h, w = image.shape[:2]
        scale = max(1.0, min(8.0, 260 / max(1, w), 110 / max(1, h)))
        if scale > 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            gray = cv2.bilateralFilter(gray, 5, 75, 75)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
            sharpened = cv2.addWeighted(clahe, 1.7, cv2.GaussianBlur(clahe, (0, 0), 1.0), -0.7, 0)
            binary = cv2.threshold(sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
            inverted = cv2.bitwise_not(binary)
        except cv2.error:
            return [image]

        return [image, gray, clahe, sharpened, binary, inverted]
