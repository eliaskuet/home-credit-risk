# Home Credit Default Risk Prediction API

This folder contains the FastAPI + Docker deployment setup for the Home Credit Default Risk project.

## Note about full features

The final model may use full (250) selected features.

For the best prediction, the `/predict` endpoint should receive all selected feature values.

However, manually typing 250 feature values in Swagger is not convenient. Therefore, this deployment provides two convenient options:

1. `GET /sample-input` endpoint  
   Returns a full JSON template containing all selected features with placeholder values.

2. `create_sample_request_from_dataset.py`  
   Creates a realistic full sample JSON from `data/outputs/04_selected_modeling_dataset.csv`.

## Required model files

Copy these files from your project `models/` folder into `deployment/models/`:

```text
06_final_trained_model.pkl
06_selected_features.json
06_optimal_threshold.json
```

## Folder structure

```text
deployment/
├── main.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── sample_request.json
├── sample_request_full_features.json
├── create_sample_request_from_dataset.py
├── test_api.py
└── data/
    ├── 04_selected_modeling_dataset.csv
└── models/
    ├── 06_final_trained_model.pkl
    ├── 06_selected_features.json
    └── 06_optimal_threshold.json
```

## Run without Docker

```bash
cd deployment
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

## Run with Docker

```bash
cd deployment
docker build -t home-credit-api .
docker run -p 8000:8000 home-credit-api
```

Open:

```text
http://127.0.0.1:8000/docs
```

## Recommended Swagger testing process

1. Start the API.
2. Open `/docs`.
3. Run `GET /health` and confirm `model_loaded = true`.
4. Run `GET /sample-input`.
5. Copy the returned `sample_request`.
6. Paste it into `POST /predict`.
7. Click Execute.


Thank you very much
Please let me know if you have any suggestion at elias.cse01-at-gmail-dot-com
