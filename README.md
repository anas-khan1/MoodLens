# MoodLens

MoodLens is a real-time facial emotion recognition project using TensorFlow and OpenCV.

## Project Layout

```text
MoodLens/
  models/              # model artifacts
    emotion_model.h5
    emotion_model.tflite
    best_model.keras   # local only (large)
  logs/                # imported historical logs/evaluation outputs
  data/                # FER-2013 dataset (train/test folders or CSV)
  api.py               # deployable HTTP API
  run.py               # orchestrator
  evaluate.py          # accuracy evaluation script
  inference.py         # local webcam app
  train.py             # training pipeline v1
  train_v2.py          # training pipeline v2
```

## Do You Need Training Now?

No. Pretrained models are already included in `models/`, so you can run inference and evaluation immediately.

## Run Inference (No Training)

```bash
python run.py --inference --model models/emotion_model.h5
```

## Check Accuracy

If dataset test split exists at `data/fer2013/test`:

```bash
# baseline + TTA
python evaluate.py --model models/emotion_model.h5 --test-dir data/fer2013/test --tta

# faster baseline only
python evaluate.py --model models/emotion_model.h5 --test-dir data/fer2013/test --no-tta
```

Typical runtime:
- Baseline only: about 20-40 seconds on a typical CPU for 7,178 FER test images.
- With `--tta`: about 1-2 minutes on CPU after batching optimizations.

## API Mode

`api.py` adds service endpoints:
- `GET /health`
- `POST /predict` (multipart form key: `image`)

Run:

```bash
python api.py
```

Test:

```bash
curl -X POST -F "image=@sample.jpg" http://127.0.0.1:8000/predict
```

## Docker Mode

```bash
docker build -t moodlens .
docker run -p 8000:8000 moodlens
```

## Environments (`venv` vs `.venv`)

- `.venv` is your active and valid environment.
- `venv` currently looks like a broken leftover folder and is not needed.

Recommended:
- keep `.venv`
- delete `venv` only if you confirm you do not need it

## GitHub Notes

- `.gitignore` keeps logs/dataset/noisy outputs out of Git.
- `models/emotion_model.h5` and `models/emotion_model.tflite` are allowed.
- `best_model.keras` is intentionally ignored because it is very large.
