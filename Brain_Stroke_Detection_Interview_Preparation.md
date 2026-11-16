# Brain Stroke Detection System

## Interview Preparation Document

> This document is based on the actual implementation in this repository. It avoids guessing and calls out any feature that is not implemented.

---

## 1. Executive Summary

This project is a full-stack brain stroke screening application built with a FastAPI backend and a Next.js frontend. The backend loads a trained Keras EfficientNetB3 model from `backend/models/efficientnet_b3_stroke.keras`, accepts uploaded CT images or PDFs, applies validation and preprocessing, and returns a stroke probability and risk level. The frontend allows users to sign in, upload CT images, view prediction history, review model information, and browse a small food/lifestyle dataset.

The actual repository contains:
- FastAPI backend with SQLite persistence
- Next.js frontend with authentication and dashboard pages
- Brain CT upload validation logic
- EfficientNetB3 model artifact and deployment config
- Docker configuration for both backend and frontend
- No separate standalone CT validator model trained in the repo
- No production-grade medical diagnosis pipeline or external hospital integration

This is best described as a research/screening support application, not a medical diagnosis system.

---

## 2. Repository Reality Check

### Actual project architecture

Frontend (Next.js) -> API requests -> FastAPI -> image validation -> preprocessing -> Keras model -> probability/result -> React UI

### What is actually implemented

- Next.js frontend with auth, dashboard, scan, history, model info, food, profile pages
- FastAPI REST API with JWT auth and SQLite database
- Image upload validation for JPEG, PNG, and PDF
- EfficiencyNetB3 Keras model inference
- Probability thresholding using 0.355
- Risk levels: LOW / MODERATE / HIGH / VERY HIGH
- Prediction history persisted in SQLite
- PDF report generation
- Food/lifestyle recommendation records
- Docker Compose for frontend and backend

### Not implemented in the project

- Separate brain CT validator model trained separately: Not implemented as a classifier model
- Real medical-grade diagnosis workflow: Not implemented
- Database service such as PostgreSQL/MongoDB: SQLite is used instead
- Real hospital system integration: Not implemented
- Model monitoring pipeline or MLflow: Not implemented
- Kubernetes or cloud deployment config: Not implemented
- Async worker queue, Redis, Kafka, object storage: Not implemented
- Explainability layers like Grad-CAM or SHAP: Not implemented
- User password reset email flow: The frontend page exists as a placeholder and the backend does not implement the actual password reset API

---

## 3. Folder Structure and Responsibilities

### Root

- `README.md`: top-level run instructions and Docker usage
- `compose.yaml`: Docker Compose configuration for the API and frontend
- `.gitignore`: standard project ignore rules
- `.gitattributes`: Git LFS configuration for `backend/models/efficientnet_b3_stroke.keras`

### Backend

- `backend/Dockerfile`: builds the Python API container
- `backend/requirements.txt`: Python dependencies
- `backend/README.md`: backend runtime notes
- `backend/app/main.py`: FastAPI application, auth, validation, endpoints, DB, report generation
- `backend/app/model.py`: loads the Keras model and performs raw inference
- `backend/app/preprocess.py`: image preprocessing utility
- `backend/models/deployment_config.json`: runtime model settings
- `backend/models/metrics.json`: stored test metrics
- `backend/models/efficientnet_b3_stroke.keras`: saved trained EfficientNetB3 model artifact
- `backend/brain_stroke_food_risk_dataset.json`: general food/lifestyle dataset used for recommendations

### Frontend

- `frontend/Dockerfile`: builds the Next.js app
- `frontend/package.json`: Node app dependencies and scripts
- `frontend/src/lib/api.ts`: shared API helper with token management and request logic
- `frontend/src/components/AppShell.tsx`: shell, nav, auth state, theme toggle
- `frontend/src/app/...`: route pages for login, register, dashboard, scan, history, model, profile, food, admin

---

## 4. Actual Project Purpose

The purpose of this project is to provide a screening tool for identifying possible brain stroke risk from CT scan images, using an image-based deep learning model and a web interface. The model outputs a probability of stroke, and the application maps that probability to risk levels. Its intention is to support research and screening workflows, not to replace clinical diagnosis.

### Real-world use case

A user uploads a CT scan in PNG/JPG/PDF format. The backend validates that the input is a grayscale brain CT-like image, preprocesses it to the expected 300x300 RGB format, runs the EfficientNetB3 model, and returns the stroke probability. The result is displayed in the frontend with a risk label and a recommendation page.

### Target users

- End users performing image upload and predictions
- Researchers or demos using the platform
- Administrative users viewing aggregate prediction stats
- Not designed as a clinician-facing medical device in this repo

---

## 5. Functional Requirements

From the actual implementation:

- User registration and login
- Image upload for CT scan files
- PDF upload support by reading the first page
- Grayscale CT scan validation before inference
- Model inference on uploaded image
- Probability and prediction label output
- Risk level classification
- Prediction history per user
- User profile management
- Admin dashboard with platform stats
- Food and lifestyle themed recommendations
- PDF report generation for prediction records

### Non-functional requirements

- FastAPI backend for HTTP API
- Next.js frontend for responsive web UI
- JWT-based user auth
- SQLite file-based persistence
- Docker Compose setup for local deployment
- Simple security assumptions for demo environment
- Not enough production safeguards for clinical deployment

---

## 6. Actual Backend Architecture

The backend is in `backend/app/main.py` and is a single FastAPI application. It includes:

- authentication and authorization with JWT
- SQLite database initialization
- upload handling and file storage under `uploads/`
- CT validation logic
- preprocessing with `process_image`
- model inference via `predict()`
- prediction storage and retrieval
- admin dashboard endpoints
- PDF report generation
- food dataset endpoints

### Database implementation

The repository uses SQLite, not PostgreSQL or MongoDB. The application creates tables for:
- `users`
- `predictions`
- `food_items`
- `model_versions`

The database path is controlled by environment variable `DATABASE_PATH`, defaulting to a file near the backend root. This is implemented in `main.py`.

### File storage

Uploaded image files are saved under `UPLOAD_DIR`, which defaults to `backend/uploads` or a configured Docker volume path. A prediction stores a reference path like `uploads/{user_id}/{filename}`.

### Security note

The app enables CORS with `allow_origins=["*"]`, which is permissive and suitable for demos but not for production. JWT secret is set from environment variable `JWT_SECRET` with a default local demo secret.

---

## 7. Actual ML Model

### Model name

From `backend/models/deployment_config.json`:

- model name: `EfficientNetB3_Brain_Stroke`
- version: `PK_demo`
- backbone: `EfficientNetB3`
- image size: `[300, 300]`
- color mode: `rgb`
- input pixel range: `[0,255]`
- threshold: `0.355`
- classes: `0 = NORMAL`, `1 = STROKE`

### Saved artifact

The repo contains the file `backend/models/efficientnet_b3_stroke.keras` and uses `tf.keras.models.load_model(..., compile=False)` in `backend/app/model.py`.

### Model loading logic

`backend/app/model.py` does the following:
1. Reads `deployment_config.json`
2. Locates the Keras model file
3. Loads the model with TensorFlow/Keras
4. Runs `model.predict(img_array, verbose=0)`
5. Extracts the first value as `stroke_probability`
6. Converts it into a binary prediction using `stroke_probability >= threshold`

### Actual threshold

The threshold is fixed at `0.355` in `deployment_config.json`, and the model output is compared to that threshold. That means a value above 0.355 is treated as `STROKE` and below as `NORMAL`.

### Binary classification output

The model is binary classification with only two output classes:

- `0 -> NORMAL`
- `1 -> STROKE`

This is explicit in code and config.

---

## 8. Actual Architecture of the Model Layer by Layer

### EfficientNet concept

EfficientNet is a family of convolutional neural networks designed to scale depth, width, and resolution systematically using compound scaling. In this project, the trained model artifact names the backbone as `EfficientNetB3`, which is a mid-sized EfficientNet variant.

### Why EfficientNet was chosen in this project

The repository shows the deployed model configuration names the backbone as `EfficientNetB3` and uses it as a pretrained CNN. This suggests transfer learning was used, but the repository does not include the original training notebook or code for the training loop. The project intentionally stores the trained model artifact rather than re-training it in the app at runtime.

### Transfer learning evidence

The repo contains only the model artifact and deployment config, not the training script. However, the use of a pre-trained EfficientNet checkpoint in a real application is consistent with transfer learning. The actual code in `model.py` simply loads the trained model and calls `predict()`. It does not perform additional fine-tuning during runtime.

### Model runtime behavior

The model is loaded once at Python startup. Inference is done by calling `predict(img_array)`, which uses the saved Keras model without retraining or optimization at runtime.

### Important reality note

The repo does not include layer-by-layer training code, optimizer settings, learning rate schedule, freezing strategy, or training notebook details. The training details cannot be reconstructed from the repository alone. Therefore, any claims about the exact training methodology must be limited to what is visible in the code and the saved model artifact.

---

## 9. Dataset and Training Metadata

### Dataset metadata available in the repo

The repo contains:
- `backend/models/metrics.json`
- `backend/models/deployment_config.json`
- `backend/brain_stroke_food_risk_dataset.json`

The metrics file states:

- model: `EfficientNetB3`
- source: `PK_demo test split`
- threshold: `0.355`
- accuracy: `0.9429000751314801`
- precision: `0.9638932496075353`
- recall: `0.9205397301349325`
- f1_score: `0.941717791411043`
- roc_auc: `0.9850142699734471`
- pr_auc: `0.9871285726384252`
- confusion_matrix: `[[641, 23], [53, 614]]`
- train_images: `6211`
- validation_images: `1331`
- test_images: `1331`

### Dataset structure

The actual training dataset code is not present in the repo, so the exact dataset source, class balance, and cleaning pipeline cannot be fully reconstructed. The app does not include any training pipeline or data loader scripts.

### What is clear from the repository

- The project is image-based classification
- It uses a binary label space: normal vs stroke
- It uses a held-out test split according to the metric file
- Image input size is 300x300 RGB
- The model probably saw a mix of CT images and normal/abnormal cases, but the exact class distribution and preprocessing pipeline cannot be confirmed from the repository alone

> The repo contains the deployed model and metrics, but not the training notebook or dataset script.

---

## 10. Preprocessing Pipeline

### Actual preprocessing flow

The app uses a preprocessing utility in `backend/app/preprocess.py`.

- Reads image bytes
- Opens with `PIL.Image.open`
- Converts to `RGB`
- Resizes to `(300, 300)` with `Image.Resampling.NEAREST`
- Converts to NumPy float32
- Adds batch dimension using `np.expand_dims(..., axis=0)`

Important details:
- There is no explicit normalization to `[0,1]` in the runtime code
- The config says `input_pixel_range: [0,255]`
- The code uses `dtype=np.float32` but does not divide by 255

This matches the note in the comments that the model expects pixel values in the original 0-255 range, not normalized floats.

### PDF handling

The backend supports PDF uploads via `fitz` (`PyMuPDF`).

- It opens the first page of the PDF
- Converts the page to a pixmap
- Converts to an RGB PIL image
- Saves it as PNG bytes and then passes it through `process_image`

### Grayscale validation gate

The validation function `validate_brain_ct_upload(...)` in `backend/app/main.py` does the following:

- accepts PNG/JPG/PDF
- for image input, converts to RGB
- computes a grayscale distortion metric from channel differences
- if the mean channel distortion is greater than `12`, it rejects the file with: `Only grayscale brain CT scan images are supported.`

This is a lightweight validation gate, not a separate trained validator model.

---

## 11. Brain CT Validation Gate

### Why it is necessary

The backend explicitly blocks arbitrary images or color-heavy inputs before passing them to the stroke model. This is important because the model expects CT-like grayscale images.

### Actual implementation

`validate_brain_ct_upload` checks:
- file type
- image readability
- image dimensions
- grayscale similarity
- PDF conversion

### What this means

This is a security and sanity validation step. It prevents obvious non-CT uploads from reaching the model, but it is not a medical-grade classifier. It is not a separate validator neural network; it is a simple image acceptance rule.

> Not implemented in this project: a dedicated CT-vs-non-CT classifier model.

---

## 12. API Analysis

### API framework

The backend uses FastAPI and Pydantic. It uses:
- `FastAPI` instance
- `UploadFile = File(...)`
- `Depends` for JWT auth
- `BaseModel` for request validation
- `HTTPException` for explicit error handling
- `CORSMiddleware` for CORS

### Backend endpoints discovered in the repo

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Simple running check |
| `/health` | GET | Health status with database and model status |
| `/info` | GET | Model metadata and metrics |
| `/auth/register` | POST | Register a new user |
| `/auth/login` | POST | Login and receive JWT |
| `/auth/logout` | POST | Demo logout |
| `/auth/me` | GET | Fetch current authenticated user |
| `/profile` | GET | View profile |
| `/profile` | PUT | Update profile |
| `/profile/change-password` | POST | Change password |
| `/predict` | POST | Submit CT image and receive prediction |
| `/predictions` | GET | List current user's predictions |
| `/predictions/{prediction_id}` | GET | View one prediction |
| `/predictions/{prediction_id}` | DELETE | Delete one prediction |
| `/reports/{prediction_id}` | GET | Generate PDF report |
| `/food` | GET | List all food items |
| `/food/{food_id}` | GET | Fetch one food item |
| `/model` | GET | Return model metadata and threshold |
| `/admin/dashboard` | GET | Admin stats |
| `/admin/users` | GET | Admin user list |
| `/admin/predictions` | GET | Admin predictions list |
| `/uploads/{relative_path}` | GET | Serve uploaded files |
| `/healthz` | GET | A simple health endpoint |

### Request lifecycle

1. Frontend sends POST request with multipart form data
2. FastAPI parses the uploaded file and the auth token
3. Backend validates the content type and file
4. File is checked for grayscale CT suitability
5. PDF or image is converted to a 300x300 RGB array
6. Model predicts the stroke probability
7. Risk level is assigned from probability thresholds
8. SQLite saves the prediction record
9. Result JSON is returned to the frontend

### Files uploaded

The backend accepts file uploads with `multipart/form-data` and stores them in a local upload directory. The response includes `image_reference` and `timestamp` for display.

---

## 13. Frontend Architecture

### Stack

- Next.js 16.3.5
- React 19.2.8
- TypeScript
- `fetch` based API calls
- localStorage for token persistence

### Pages implemented

- `/login`
- `/register`
- `/dashboard`
- `/scan`
- `/history`
- `/history/[id]`
- `/model`
- `/food`
- `/profile`
- `/admin`
- `/reset-password` (placeholder message)

### Frontend flow

1. User opens app and is redirected to login or dashboard depending on token presence
2. User selects or drops a PNG/JPG/PDF file
3. File preview appears locally in the browser
4. User clicks “Start Prediction”
5. `FormData` is sent to `/predict`
6. Response JSON is stored in React state
7. UI shows stroke probability, normal probability, risk badge, and prediction

### API helper

`frontend/src/lib/api.ts` centralizes:
- token retrieval and storage
- header injection for Authorization
- automatic JSON parsing
- error handling for 401 auth failure
- redirect to `/login` when a token is invalid or missing

### Communication between frontend and backend

The frontend uses `fetch` with `NEXT_PUBLIC_API_URL` and defaults to `http://localhost:8000` when env var is missing.

---

## 14. Docker Architecture

### Docker Compose configuration

`compose.yaml` defines two services:

- `api`: builds from `./backend` and exposes port `8000`
- `frontend`: builds from `./frontend` and exposes port `3000`

A named Docker volume named `api_data` is mounted at `/data` and stores the SQLite database and uploaded files.

### Dockerfile role

#### Backend Dockerfile
- uses `python:3.11-slim`
- installs `libgomp1`
- copies `requirements.txt` and installs Python packages
- copies `app/` and `models/`
- exposes port `8000`
- starts with `uvicorn app.main:app --host 0.0.0.0 --port 8000`

#### Frontend Dockerfile
- uses `node:20-alpine`
- runs `npm ci`
- copies source
- exposes port `3000`
- starts dev server with `npm run dev -- --hostname 0.0.0.0`

### Port mapping

- Frontend: `3000:3000`
- Backend: `8000:8000`

The frontend reads `NEXT_PUBLIC_API_URL=http://localhost:8000` for API requests.

---

## 15. Authentication and Authorization

The backend implements JWT-based auth using `PyJWT` and `bcrypt`.

### Actual auth flow

- user registers with email/password
- backend hashes password using `bcrypt`
- server issues JWT token
- frontend stores token in `localStorage`
- Authorization header is attached for protected routes
- `/auth/me` validates the token and loads the current user from SQLite

### Admin access

The application sets a `role` field. The default admin user is created in `init_db()` with:
- email: `admin@gmail.com`
- password: `abc@12345678`

### Important note

This is an internal demo auth flow, not a production authentication system with email verification, reset tokens, MFA, or secure session management.

---

## 16. Prediction Output and Risk Logic

The backend uses:

`risk_level_from_probability(probability)`

- `< 0.30` -> `LOW`
- `< 0.60` -> `MODERATE`
- `< 0.80` -> `HIGH`
- `>= 0.80` -> `VERY HIGH`

The `normal_probability` is computed as `1 - stroke_probability` with clamping to `[0,1]`.

### Sample output structure returned by `/predict`

- `stroke_probability`
- `normal_probability`
- `prediction`
- `risk_level`
- `model_name`
- `model_version`
- `disclaimer`
- `timestamp`
- `prediction_id`

---

## 17. Food Recommendations

The repository includes a food dataset and exposes endpoints:

- `/food`
- `/food/{food_id}`

The `food_items` table contains entries such as spinach, broccoli, blueberries, walnuts, salmon, etc. It is a general lifestyle guidance dataset, not a medical nutrition treatment engine.

The project does not claim that these foods medically prevent stroke. The dataset language is general and educational.

### Important note

The food recommendation feature is a general wellness feature and not a clinical recommendation engine.

---

## 18. Actual Metrics and Interpretation

The model metrics are stored in `backend/models/metrics.json`:

| Metric | Value |
|---|---:|
| Accuracy | 0.9429 |
| Precision | 0.9639 |
| Recall | 0.9205 |
| F1-score | 0.9417 |
| ROC-AUC | 0.9850 |
| PR-AUC | 0.9871 |

Confusion matrix:

`[[641, 23], [53, 614]]`

Interpretation:
- True negatives: 641
- False positives: 23
- False negatives: 53
- True positives: 614

### Why recall matters in medical screening

Recall measures how many actual stroke cases the model catches. In medical screening, missing a true positive can be dangerous because a patient with stroke symptoms may be told the case is normal. This is why recall is usually treated as especially important in screening workflows.

---

## 19. Interview Answers

### A) 30-second answer

“I built a full-stack brain stroke screening application using a FastAPI backend and Next.js frontend. The app accepts CT images or PDFs, validates the input, preprocesses it to 300x300 RGB, and runs a saved EfficientNetB3 model to estimate stroke probability. It then returns a risk level and stores the prediction in SQLite. The project is designed as a research and screening support tool, not a clinical diagnosis system.”

### B) 1-minute answer

“I developed a brain stroke detection system where the frontend lets a user upload a CT scan and the backend validates whether it looks like a grayscale brain CT image before inference. The backend preprocesses the image to match the model input, loads an EfficientNetB3 Keras model, and outputs a stroke probability using a threshold of 0.355. The result is mapped to LOW, MODERATE, HIGH, or VERY HIGH risk, and the prediction is stored in a SQLite database. I also built a dashboard, auth flow, historical scan records, and a report generator. The key point is that this is a research screening tool, not a medical diagnosis system.”

### C) 2-minute answer

“My project is a full-stack stroke screening platform. On the frontend, users can sign up, log in, upload CT images, and review prediction history. On the backend, FastAPI validates the uploaded file, converts the image to the expected preprocessing format, and runs a saved EfficientNetB3 model. The deployment config sets the model input to 300x300 RGB and the prediction threshold to 0.355. The backend then computes stroke probability, converts it to risk levels, and stores the result in SQLite. I also included user profiles, admin metrics, food/lifestyle guidance, and report generation. The architecture is intentionally simple and deployable with Docker Compose. The main technical focus was combining image preprocessing, deep learning inference, and a secure web API while keeping the application explainable and easy to demo.”

### D) 5-minute detailed answer

“I built this as a full-stack medical screening demo that uses computer vision and deep learning for brain CT classification. The project has a Next.js frontend and a FastAPI backend. The user visits the web app, logs in, and uploads a CT image or a PDF containing the scan. On the backend, the uploaded file is checked for validity and grayscale CT suitability. The app accepts PNG/JPG/PDF, converts the PDF first page when needed, and then preprocesses the image into a 300x300 RGB array. The model loaded from the Keras artifact is EfficientNetB3 and the configuration says the threshold is 0.355. The output is a probability between 0 and 1; anything above 0.355 is treated as STROKE, otherwise NORMAL. The backend calculates a normal probability as 1 minus stroke probability and maps it to risk categories: LOW, MODERATE, HIGH, and VERY HIGH. The frontend then displays the result, probability, and history. The app also stores each prediction in SQLite, keeps a user profile, exposes an admin dashboard, and generates PDF reports. The codebase is meant for screening support and research, not diagnosis. I would describe the project as a practical full-stack ML system rather than as a clinical-grade product.”

---

## 20. Important Interview Questions and Strong Answers

### Q: Why did you prioritize recall?

A: In screening workflows, false negatives are dangerous because a stroke case can be missed. Recall measures how well the model catches true stroke cases, so it is more clinically meaningful than raw accuracy alone.

### Q: What is more dangerous: false positive or false negative?

A: In this context, a false negative is more dangerous, because a patient who actually has a stroke could be missed. False positives are still important, but a missed stroke case is more harmful in a screening system.

### Q: Why is accuracy alone insufficient?

A: Accuracy can be misleading when class imbalance exists. A model can look accurate while missing many stroke cases. For this project, precision, recall, F1-score, ROC-AUC, and PR-AUC are more informative.

### Q: How did you choose the threshold?

A: The repo uses a fixed threshold of 0.355 from the deployment config. That threshold is stored with the model and used consistently by the inference pipeline. I would treat threshold selection as a deployment decision chosen to optimize screening sensitivity while balancing false alarms.

### Q: Why not just use 0.5?

A: Because the project metadata shows a threshold of 0.355 specifically. For screening, a lower threshold gives a more sensitive model and can reduce missed strokes, but it may increase false positives. In medical screening, sensitivity is often prioritized.

### Q: Why not use a traditional ML model instead of EfficientNet?

A: The project is based on image classification, and CNNs are well suited to image features. EfficientNet is a strong transfer-learning choice for relatively compact model size and good performance on image tasks.

### Q: Why not use YOLO?

A: YOLO is object detection oriented and not necessary for image-level classification of a CT scan. The project is not identifying objects or bounding boxes; it is classifying the overall scan as normal or stroke.

### Q: Why is the CT validation step needed?

A: Because the model is intended for CT scans and not arbitrary image uploads. The validation step rejects malformed or non-CT-like images before running the model, reducing invalid predictions and avoiding misuse.

### Q: Why not directly classify every uploaded image?

A: Because a user could upload a photograph, PDF, or unrelated file. The current project expects grayscale CT scans and has a validation gate to ensure the model is only used on suitable input.

---

## 21. Stronger Technical Cross-Questions

### Q: How do you know the model is not overfitting?

A: The repo includes train/validation/test counts and test metrics. It reports 0.9429 accuracy and ROC-AUC 0.985, which suggests generalization on the held-out test set. However, the repository does not include training curves or a full validation monitoring report, so I would not claim exhaustive overfitting analysis beyond that.

### Q: What happens if the CT image comes from a different scanner or hospital?

A: The model is not explicitly trained for scanner-domain adaptation. The current project does not implement domain normalization or calibration. In a production system, I would need scanner-specific fine-tuning, data augmentation, and external validation to reduce domain shift risk.

### Q: Why is the app not a medical diagnosis system?

A: The code explicitly says the application is a research/screening tool and not a clinical diagnosis. This is important because it indicates the application is meant to support screening, not make patient management decisions.

### Q: How would you scale the API?

A: The current repo does not include scaling infrastructure. A production path would include load balancing, separate inference service, model versioning, queueing, and monitoring. This app is currently a single FastAPI server with SQLite, which is acceptable for demo/local deployment.

### Q: What would you improve next?

A: I would add model versioning, more rigorous file validation, better security, automated testing, a database for prediction history, and a distinct inference service. I would also add monitoring and retraining workflows.

---

## 22. Challenges I Faced

### Challenge 1: Model artifact and runtime config existed without training code

- Problem: The repo contains the model file and deployment config, but no training notebook or script.
- Cause: The project stores the trained model artifact rather than the full training pipeline.
- Investigation: Review `deployment_config.json`, `metrics.json`, and `model.py`.
- Solution: The app loads the saved model and uses the config for input size and threshold.
- Lesson: For interviews, be explicit that the repository contains the deployed model and metrics, but not the original training code.

### Challenge 2: A validation gate exists, but it is not a separate validator model

- Problem: It is easy to assume a separate CT validator model exists.
- Cause: The code includes a file validation function but not a trained detector model.
- Investigation: Read `validate_brain_ct_upload` in `main.py`.
- Solution: Describe it as a file validation gate, not a trained model validator.
- Lesson: Separate validation logic and separate validation model are not the same.

### Challenge 3: No database service is configured in the repo

- Problem: The project has prediction persistence, but no database service definition beyond SQLite.
- Cause: The backend opens a SQLite connection directly.
- Investigation: Review `get_db_connection()` and `init_db()`.
- Solution: Clarify that the project uses SQLite and not PostgreSQL or MongoDB.
- Lesson: Always mention the exact persistence technology used.

### Challenge 4: Food recommendations are general guidance, not medical advice

- Problem: It is easy to overstate the food system as a medical treatment plan.
- Cause: The dataset is lifestyle-oriented text and not medically validated.
- Investigation: Review the food table entries and their wording in `main.py`.
- Solution: Describe it as research-oriented lifestyle guidance only.
- Lesson: Keep a careful distinction between screening support and clinical nutrition advice.

---

## 23. Facts I Must Memorize

- Model file: `backend/models/efficientnet_b3_stroke.keras`
- Model config file: `backend/models/deployment_config.json`
- Model name: `EfficientNetB3_Brain_Stroke`
- Model version: `PK_demo`
- Input size: `300x300`
- Color mode: `RGB`
- Threshold: `0.355`
- Output classes: `NORMAL` and `STROKE`
- Backend framework: `FastAPI`
- Frontend framework: `Next.js`
- Database: `SQLite`
- Docker Compose services: `api` and `frontend`
- Backend port: `8000`
- Frontend port: `3000`
- Risk levels: `LOW`, `MODERATE`, `HIGH`, `VERY HIGH`
- Accuracy: `0.9429`
- Precision: `0.9639`
- Recall: `0.9205`
- F1: `0.9417`
- ROC-AUC: `0.9850`
- PR-AUC: `0.9871`
- The project is a research/screening tool, not a clinical diagnosis system

---

## 24. Things I Should Not Claim in an Interview

- I should not claim there is a separate CT validator model unless one is actually present.
- I should not claim the repo trains the model during runtime.
- I should not claim that the food recommendations are medical treatment.
- I should not claim there is a production-grade hospital integration.
- I should not claim there are Kubernetes, Redis, Kafka, or object storage components unless they are in the repo.
- I should not claim this is an FDA-grade or clinical-grade diagnosis product.
- I should not claim the training dataset details beyond what is in `metrics.json` and configuration.
- I should not claim a database service such as PostgreSQL or MongoDB is used when the actual code uses SQLite.

---

## 25. 30-Second Pitch

“I developed a brain stroke screening web application using FastAPI and Next.js. Users upload CT scans, the backend validates the file, preprocesses it to the required model input, and runs a saved EfficientNetB3 model to estimate stroke probability. The result is mapped to risk levels and stored in SQLite, and the frontend shows the prediction, history, and reports. It is designed as a research and screening support tool rather than a clinical diagnosis system.”

## 26. 1-Minute Pitch

“I built a full-stack brain stroke detection system that uses a deep learning model to classify CT scans as NORMAL or STROKE. The frontend lets users upload PNG, JPG, or PDF scans, while the FastAPI backend validates the input, preprocesses it to 300x300 RGB, and loads a saved EfficientNetB3 Keras model with a threshold of 0.355. The app then returns a stroke probability and risk level, saves the prediction in SQLite, and shows the user’s scan history and reports. The project is implemented with Docker, JWT-based auth, and a simple admin dashboard to provide a practical full-stack ML workflow for screening support.”

## 27. 2-Minute Pitch

“My project is a brain stroke detection and screening platform. The user interacts with a React/Next.js interface where they can sign in, upload a CT scan, and view the model’s result. The backend is built in FastAPI and handles authentication, file validation, preprocessing, and model inference. The preprocessing pipeline converts uploaded images to RGB and resizes them to 300x300, matching the saved Keras EfficientNetB3 model. The model returns a probability score, and an explicit threshold of 0.355 is used to classify the case as NORMAL or STROKE. The backend then calculates a risk level and persists the result to SQLite. I also built report generation, a prediction history page, and a food/lifestyle dataset to make the app feel like a complete clinical screening demo. The main goal was to combine AI inference, API design, and a web frontend into a realistic ML product workflow. It is intentionally positioned as a research and screening support tool rather than a clinical diagnosis system.”

---

## 28. Final Reality Check

This project is a solid full-stack AI demo that combines:
- deep learning image classification
- REST API implementation
- web application UX
- model deployment as a saved Keras artifact
- risk classification and persistence
- Dockerized local deployment

It is a meaningful project for interviews, but the key to answering questions correctly is to be precise:

- say what is implemented
- say what is not implemented
- avoid overstating clinical claims
- call out the repository limitations honestly

This project is strong as a full-stack ML screening application, but it is not a production medical device.
