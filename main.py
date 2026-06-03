import pickle
import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}


def list_image_paths(folder: Path):
    return [
        p
        for p in sorted(folder.rglob('*'))
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def init_face_detector():
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError(f'Unable to load Haar cascade from {cascade_path}')
    return detector


FACE_DETECTOR = init_face_detector()


def get_face_recognizer():
    if not hasattr(cv2, 'face'):
        raise RuntimeError('OpenCV face module is unavailable. Install opencv-contrib-python.')
    return cv2.face.LBPHFaceRecognizer_create()


def load_labels(labels_path: Path):
    if not labels_path.exists():
        raise FileNotFoundError(f'Labels file not found: {labels_path}')
    with open(labels_path, 'rb') as f:
        return pickle.load(f)


def save_labels(labels_path: Path, labels):
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    with open(labels_path, 'wb') as f:
        pickle.dump(labels, f)


def detect_face_crops(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = FACE_DETECTOR.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    face_crops = []
    for x, y, w, h in faces:
        crop = gray[y:y + h, x:x + w]
        if crop.size == 0:
            continue
        face_crops.append(cv2.resize(crop, (200, 200)))
    return face_crops


def train(data_dir: Path, encodings_path: Path):
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(f'Data directory not found: {data_dir}')

    model_path = encodings_path.with_suffix('.yml')
    labels_path = encodings_path.with_suffix('.labels.pkl')

    name_to_id = {}
    face_images = []
    face_labels = []
    image_count = 0
    face_count = 0

    for person_dir in sorted(data_dir.iterdir()):
        if not person_dir.is_dir():
            continue

        person_name = person_dir.name.strip()
        if not person_name:
            continue

        label_id = name_to_id.setdefault(person_name, len(name_to_id))
        for image_path in list_image_paths(person_dir):
            image_count += 1
            image = cv2.imread(str(image_path))
            if image is None:
                print(f'Warning: could not read image {image_path}')
                continue

            face_crops = detect_face_crops(image)
            if not face_crops:
                print(f'No face found in {image_path}')
                continue

            for face in face_crops:
                face_images.append(face)
                face_labels.append(label_id)
                face_count += 1

            print(f'Trained on {image_path} ({len(face_crops)} face(s))')

    if not face_images:
        raise RuntimeError('No faces were detected. Add clear face photos under data/<person_name>/.')

    recognizer = get_face_recognizer()
    recognizer.train(face_images, np.array(face_labels, dtype=np.int32))
    recognizer.save(str(model_path))
    save_labels(labels_path, name_to_id)

    print(f'Finished training: {image_count} image(s), {face_count} face(s) saved')
    print(f'Model saved to {model_path}')
    print(f'Label map saved to {labels_path}')


def capture_person(data_dir: Path, name: str, camera_index: int = 0):
    person_dir = data_dir / name
    ensure_dir(person_dir)

    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        raise RuntimeError(f'Cannot open camera index {camera_index}')

    print('Press c to capture a face image. Press q or Esc to quit.')
    saved_count = len(list_image_paths(person_dir))

    while True:
        ret, frame = capture.read()
        if not ret:
            print('Camera read failed, exiting.')
            break

        display = frame.copy()
        cv2.putText(display, f'Capturing for: {name}', (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display, 'Press c to capture, q/Esc to exit', (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imshow('Capture', display)

        key = cv2.waitKey(1) & 0xFF
        if key in {ord('q'), 27}:
            break

        if key == ord('c'):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = FACE_DETECTOR.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
            if len(faces) == 0:
                print('No face detected. Try again.')
                continue

            x, y, w, h = faces[0]
            face_crop = frame[y:y + h, x:x + w]
            if face_crop.size == 0:
                print('Detected face region is empty. Try a different pose.')
                continue

            saved_count += 1
            filename = person_dir / f'{name}_{saved_count:03d}.jpg'
            cv2.imwrite(str(filename), face_crop)
            print(f'Saved face image: {filename}')

    capture.release()
    cv2.destroyAllWindows()


def recognize_person(roi, recognizer, id_to_name, confidence_threshold: float = 70.0):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    faces = FACE_DETECTOR.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        return None

    x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
    face_crop = gray[y:y + h, x:x + w]
    if face_crop.size == 0:
        return None

    face_crop = cv2.resize(face_crop, (200, 200))
    label_id, confidence = recognizer.predict(face_crop)
    if confidence > confidence_threshold:
        return None

    return id_to_name.get(label_id, None)


def recognize_live(encodings_path: Path, camera_index: int = 0, yolo_model: str = 'yolov8n.pt', confidence_threshold: float = 70.0, min_confidence: float = 0.4):
    model_path = encodings_path.with_suffix('.yml')
    labels_path = encodings_path.with_suffix('.labels.pkl')
    labels = load_labels(labels_path)
    id_to_name = {label_id: name for name, label_id in labels.items()}

    recognizer = get_face_recognizer()
    recognizer.read(str(model_path))

    print(f'Loaded {len(labels)} labels from {labels_path}')
    print(f'Loaded face model from {model_path}')

    detector = YOLO(yolo_model)
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        raise RuntimeError(f'Cannot open camera index {camera_index}')

    print('Press q or Esc to exit live recognition.')

    while True:
        ret, frame = capture.read()
        if not ret:
            print('Camera read failed, exiting.')
            break

        results = detector(frame)[0]
        names = results.names
        boxes = results.boxes

        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            classes = boxes.cls.cpu().numpy().astype(int)
            confidences = boxes.conf.cpu().numpy()

            for box, cls_id, confidence in zip(xyxy, classes, confidences):
                label_name = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else names[cls_id]
                if label_name != 'person' or confidence < min_confidence:
                    continue

                x1, y1, x2, y2 = [int(v) for v in box]
                roi = frame[y1:y2, x1:x2]
                if roi.size == 0:
                    continue

                recognized_name = recognize_person(roi, recognizer, id_to_name, confidence_threshold)
                display_name = recognized_name if recognized_name else 'unknown'
                label = f'{display_name} {confidence:.2f}'
                color = (0, 255, 0) if recognized_name else (0, 128, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, max(y1 - 10, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.imshow('Live person recognition', frame)
        key = cv2.waitKey(1) & 0xFF
        if key in {ord('q'), 27}:
            break

    capture.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='Person recognition with YOLO and face learning from data folders.')
    subparsers = parser.add_subparsers(dest='command', required=True)

    train_parser = subparsers.add_parser('train', help='Train face model from labeled data folders.')
    train_parser.add_argument('--data-dir', default='data', help='Folder with subfolders for each person.')
    train_parser.add_argument('--encodings', default='encodings.pkl', help='Base path for saved model and labels.')

    capture_parser = subparsers.add_parser('capture', help='Capture face images from the camera for a person.')
    capture_parser.add_argument('--name', required=True, help='Person name (subfolder under data).')
    capture_parser.add_argument('--data-dir', default='data', help='Folder where person subfolders are stored.')
    capture_parser.add_argument('--camera', type=int, default=0, help='Camera device index.')

    recognize_parser = subparsers.add_parser('recognize', help='Run live recognition using YOLO and face matching.')
    recognize_parser.add_argument('--encodings', default='encodings.pkl', help='Base path for saved model and labels.')
    recognize_parser.add_argument('--camera', type=int, default=0, help='Camera device index.')
    recognize_parser.add_argument('--yolo-model', default='yolov8n.pt', help='YOLO model path or name.')
    recognize_parser.add_argument('--confidence-threshold', type=float, default=70.0, help='Max LBPH confidence for a valid match (lower = stricter).')
    recognize_parser.add_argument('--min-confidence', type=float, default=0.4, help='Minimum YOLO detection confidence for persons.')

    args = parser.parse_args()
    if args.command == 'train':
        train(Path(args.data_dir), Path(args.encodings))
    elif args.command == 'capture':
        capture_person(Path(args.data_dir), args.name, camera_index=args.camera)
    elif args.command == 'recognize':
        recognize_live(Path(args.encodings), camera_index=args.camera, yolo_model=args.yolo_model, confidence_threshold=args.confidence_threshold, min_confidence=args.min_confidence)


if __name__ == '__main__':
    main()
