# Persons Recognition

A simple Python app for training and recognizing people from a folder of labeled face images.

## Features

- `train`: create face encodings from `data/<person_name>/` folders
- `capture`: capture face photos from a webcam into a named person folder
- `recognize`: live camera mode using YOLO for person detection plus face recognition

## Setup

1. Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Folder Layout

Place training images under `data/` using one folder per person:

```
data/
  Alice/
    alice1.jpg
    alice2.jpg
  Bob/
    bob1.jpg
```

## Commands

Train the model from the labeled folders:

```bash
python main.py train --data-dir data --encodings encodings.pkl
```

Capture new face images for a person:

```bash
python main.py capture --name Alice --data-dir data --camera 0
```

Run live recognition with your camera:

```bash
python main.py recognize --encodings encodings.pkl --camera 0
```

If a detected person cannot be matched to a known face, the app labels them as `unknown`.

## Notes

- The app uses YOLO for person detection and OpenCV LBPH for face recognition.
- When capturing images, press `c` to save a face crop and `q` or `Esc` to exit.
- The model is saved as `encodings.yml` and the labels map is saved as `encodings.labels.pkl` when using the default `--encodings encodings.pkl` base path.
