import argparse
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(
        description='Train a YOLO model for license plate detection.'
    )
    parser.add_argument(
        '--weights',
        type=str,
        default='yolov8n.pt',
        help='Base model weights file (for fine-tuning or starting from pretrained weights).',
    )
    parser.add_argument(
        '--data',
        type=str,
        default='data_license_plate.yaml',
        help='Path to the YOLO data config file.',
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=300,
        help='Number of training epochs.',
    )
    parser.add_argument(
        '--imgsz',
        type=int,
        default=640,
        help='Training image size.',
    )
    parser.add_argument(
        '--batch',
        type=int,
        default=16,
        help='Batch size for training.',
    )
    parser.add_argument(
        '--device',
        type=str,
        default='0',
        help='Device to use for training, e.g. 0, 1, cpu.',
    )
    parser.add_argument(
        '--name',
        type=str,
        default='yolov11_license_plate',
        help='Name for the training run output folder.',
    )
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        name=args.name,
    )


if __name__ == '__main__':
    main()
