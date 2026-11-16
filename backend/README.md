# Brain Stroke CT Classification Backend

FastAPI inference service for the EfficientNetB3 hard-example stroke model.

## Runtime Layout

- `app/`: API, image preprocessing, and model inference.
- `models/final_efficientnet_b3_stroke_hard_examples.keras`: trained model.
- `models/deployment_config.json`: input size, class labels, preprocessing, and threshold.
- `models/metrics.json`: evaluation metrics, when provided with the model.

The model expects RGB images resized to 300 x 300 using bilinear interpolation, with pixel values in the 0-255 range. The API accepts image uploads and PDFs (the first page is used). Predictions use the threshold `0.345`.

## Run

From the repository root, run `docker compose up --build`. The API is available at `http://localhost:8000` and its interactive documentation at `/docs`.

For local development, install `requirements.txt` and run `uvicorn main:app --app-dir app --host 0.0.0.0 --port 8000`.

This model is intended for research and screening support, not as a standalone clinical diagnosis.
