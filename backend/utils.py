import json
import os
import re
from pathlib import Path

DATA_FILE = Path(__file__).parent / 'plates.json'
PLATE_REGEX = re.compile(r'^[A-Z0-9]{5,8}$')


def load_plate_registry():
    if not DATA_FILE.exists():
        return []

    try:
        content = DATA_FILE.read_text(encoding='utf-8')
        data = json.loads(content)
        if isinstance(data, list):
            return data
    except (json.JSONDecodeError, OSError):
        pass

    return []


def save_plate_registry(records):
    try:
        DATA_FILE.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding='utf-8')
    except OSError:
        pass


def normalize_plate(plate: str) -> str:
    if not isinstance(plate, str):
        return ''

    cleaned = re.sub(r'[^A-Z0-9]', '', plate.strip().upper())
    return cleaned


def validate_plate(plate: str) -> bool:
    return validate_plate_strict(plate)


PLATE_PATTERNS = [
    r'^\d{3}[A-Z]{3}\d{2}$', 
]

LETTER_TO_DIGIT = {
    'O': '0', 'Q': '0', 'D': '0',
    'I': '1', 'L': '1', 'J': '1',
    'Z': '2',
    'S': '5',
    'G': '6',
    'T': '7',
    'B': '8',
}
DIGIT_TO_LETTER = {
    '0': 'O',
    '1': 'I',
    '2': 'Z',
    '5': 'S',
    '6': 'G',
    '7': 'T',
    '8': 'B',
}
PLATE_MASKS = [
    "DDDLLLDD",  # 422AKZ12
]


def normalize_ocr(text: str) -> str:
    if not text:
        return ''

    text = re.sub(r'[^A-Z0-9]', '', text.upper())
    if not text:
        return ''

    candidates = []
    for raw_candidate in _ocr_substrings(text):
        candidates.append(raw_candidate)
        for mask in PLATE_MASKS:
            if len(mask) == len(raw_candidate):
                candidates.append(_apply_plate_mask(raw_candidate, mask))

    candidates = sorted(
        dict.fromkeys(candidates),
        key=lambda candidate: (
            validate_plate_strict(candidate),
            len(candidate) == 8,
            candidate[:3].isdigit() and candidate[3:6].isalpha() and candidate[6:].isdigit(),
        ),
        reverse=True,
    )

    for candidate in candidates:
        if validate_plate_strict(candidate):
            return candidate

    return text


def _ocr_substrings(text: str):
    values = [text]

    # EasyOCR often reads the small country mark together with the plate: KZ812BJY02.
    if text.startswith('KZ') and len(text) > 2:
        values.append(text[2:])
    if 'KZ' in text:
        values.append(text.split('KZ')[-1])

    for size in (8, 7):
        if len(text) >= size:
            values.extend(text[index:index + size] for index in range(len(text) - size + 1))

    return [value for value in dict.fromkeys(values) if value]


def _apply_plate_mask(text: str, mask: str) -> str:
    converted = []
    for char, expected in zip(text, mask):
        if expected == 'D':
            converted.append(LETTER_TO_DIGIT.get(char, char))
        else:
            converted.append(DIGIT_TO_LETTER.get(char, char))
    return ''.join(converted)


def validate_plate_strict(plate: str) -> bool:
    if not plate:
        return False

    plate = plate.upper().replace(' ', '')

    for pattern in PLATE_PATTERNS:
        if re.match(pattern, plate):
            return True

    return False
