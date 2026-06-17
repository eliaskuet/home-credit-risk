"""
uvicorn main:app --host 0.0.0.0 --port 8000 --reload

python test_api.py
"""

import requests

BASE_URL = "http://127.0.0.1:8989"

sample_payload = {
    "features": {
        "EXT_SOURCE_2": 0.55,
        "EXT_SOURCE_3": 0.42,
        "AMT_CREDIT": 500000,
        "AMT_INCOME_TOTAL": 150000,
        "DAYS_BIRTH": -15000,
        "DAYS_EMPLOYED": -3000
    }
}

print("Checking health endpoint...")
health_response = requests.get(f"{BASE_URL}/health", timeout=20)
print(health_response.status_code)
print(health_response.json())

print("\nGetting full sample input template...")
sample_response = requests.get(f"{BASE_URL}/sample-input", timeout=20)
print(sample_response.status_code)
sample_json = sample_response.json()
print("Number of features in sample:", sample_json.get("number_of_features"))

print("\nSending simple prediction request...")
prediction_response = requests.post(
    f"{BASE_URL}/predict",
    json=sample_payload,
    timeout=20
)

print(prediction_response.status_code)
print(prediction_response.json())

print("\nSending full template prediction request...")
full_sample_payload = sample_json["sample_request"]
full_prediction_response = requests.post(
    f"{BASE_URL}/predict",
    json=full_sample_payload,
    timeout=20
)

print(full_prediction_response.status_code)
print(full_prediction_response.json())
