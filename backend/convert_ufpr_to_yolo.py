import argparse
import shutil
from pathlib import Path
from PIL import Image


def parse_corners(line: str):
    text = line.split(':', 1)[1].strip()
    points = [tuple(map(int, p.split(','))) for p in text.split()]
    return points


def bbox_from_corners(corners):
    xs = [x for x, y in corners]
    ys = [y for x, y in corners]
    return min(xs), min(ys), max(xs), max(ys)


def convert_label(txt_path: Path, image_size):
    with txt_path.open('r', encoding='utf-8', errors='ignore') as f:
        lines = [line.strip() for line in f if line.strip()]

    corner_line = next((line for line in lines if line.startswith('corners:')), None)
    if not corner_line:
        return None

    corners = parse_corners(corner_line)
    xmin, ymin, xmax, ymax = bbox_from_corners(corners)
    width, height = image_size
    x_center = (xmin + xmax) / 2 / width
    y_center = (ymin + ymax) / 2 / height
    box_width = (xmax - xmin) / width
    box_height = (ymax - ymin) / height

    # Class 0 = plate
    return f"0 {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}\n"


def convert_split(src_split: Path, dst_images: Path, dst_labels: Path):
    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)

    txt_files = sorted(src_split.rglob('*.txt'))
    if not txt_files:
        print(f'No .txt files found in {src_split}')
        return

    for txt_path in txt_files:
        image_path = txt_path.with_suffix('.png')
        if not image_path.exists():
            continue

        with Image.open(image_path) as img:
            image_size = img.size

        label_text = convert_label(txt_path, image_size)
        if label_text is None:
            continue

        target_image = dst_images / image_path.name
        target_label = dst_labels / f'{image_path.stem}.txt'

        shutil.copy2(image_path, target_image)
        target_label.write_text(label_text, encoding='utf-8')

    print(f'Converted {len(txt_files)} labels from {src_split}')


def main():
    parser = argparse.ArgumentParser(description='Convert UFPR-ALPR annotations to YOLO format')
    parser.add_argument(
        '--source',
        type=Path,
        default=Path(__file__).resolve().parent / 'UFPR-ALPR dataset',
        help='Path to UFPR-ALPR dataset root folder',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=Path(__file__).resolve().parent / 'ufpr',
        help='Output folder for YOLO dataset',
    )
    args = parser.parse_args()

    for split in ['training', 'validation']:
        src_split = args.source / split
        dst_images = args.output / split / 'images'
        dst_labels = args.output / split / 'labels'
        convert_split(src_split, dst_images, dst_labels)

    print('Conversion complete.')


if __name__ == '__main__':
    main()
