# Aerial Object Detection

Upload a JPG, PNG or WebP image up to 15 MB and run either YOLO11s model. The preview marks the eight highest-confidence detections. The summary shows the total count, inference time, image dimensions and box coordinates in pixels.

The default model groups people and soldiers under `military_personnel`. The baseline keeps the two labels separate. See [evaluation results](reports/FINAL_REPORT.md) for the test metrics and limitations.

## Run locally

Use Python 3.13 and Node.js 22.12 or later. Place the checkpoints at these paths relative to the repository root.

| Model | Checkpoint |
| --- | --- |
| Baseline 4-class | `runs/yolo11s_640-2/weights/best.pt` |
| Merged 3-class | `runs/detect/runs/yolo11s_896_3class_ft/weights/best.pt` |

From the repository root, install the Python dependencies and start the API.

```sh
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r pyproject.toml
python -m uvicorn api.main:app --port 8000
```

In a second terminal, run the frontend.

```sh
cd web
npm ci
npm run dev
```

Open the local address printed by Vite. Try `web/public/samples/people.jpg` to compare the models. For a production preview, run `npm run build` and `npm run preview` in `web`.

## Deploy the frontend to Vercel

Set the project root to `web`, choose the Vite preset and use `npm run build` with `dist` as the output directory. Host the FastAPI app and checkpoints separately. Set `VITE_API_URL` to the API's public HTTPS base URL before building. The browser calls `/models` and `/infer/image` on that host.

On localhost, the app defaults to `http://127.0.0.1:8000`. On a hosted site without `VITE_API_URL`, visitors can preview images locally. Running a model requires a reachable API.

## Dataset scripts

Run the Python scripts from the repository root. The dataset configs expect the original images and labels under `A Multi-Class UAV Military Object Detection Datase/dataset`.

- `python -m src.eda.validate_dataset` checks for missing and orphaned labels.
- `python -m src.eda.analyze_dataset` prints the class counts and image statistics.
- `python -m src.data.merge_people_soldier` rebuilds the sibling `dataset_3class` directory.
- `python -m src.eval.evaluate` evaluates the four-class checkpoint on the test split.
- `python -m src.intel.analyze_strike_data` reads `missile_attacks_daily.csv` from the repository root.
