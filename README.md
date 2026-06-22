# Crop Recommendation System 🌾

An ML-powered web app that recommends the **best crop to grow** based on soil nutrients and weather conditions. Built with a Random Forest + Gradient Boosting ensemble and a Django REST backend.

---

## Features

- Recommends from 22 crop types
- Top-3 crop suggestions with confidence scores
- Ensemble model (Random Forest + Gradient Boosting)
- REST API + Django web interface
- Input validation with safe ranges

---

## Project structure

```
crop-recommendation/
├── app/
│   └── views.py          # Django views & prediction logic
├── model/
│   ├── train.py          # Training script
│   └── saved/            # Trained model artifacts
├── data/                 # Dataset folder
├── notebooks/            # EDA notebooks
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
pip install -r requirements.txt

# Train the model
python model/train.py

# Start Django server
python manage.py runserver
```

---

## API usage

```bash
curl -X POST http://localhost:8000/predict/ \
  -H "Content-Type: application/json" \
  -d '{
    "N": 90, "P": 42, "K": 43,
    "temperature": 21.0,
    "humidity": 82.0,
    "ph": 6.5,
    "rainfall": 202.0
  }'
```

**Response:**
```json
{
  "recommended_crop": "rice",
  "confidence": 94.2,
  "top_3": [
    {"crop": "rice", "confidence": 94.2},
    {"crop": "maize", "confidence": 3.8},
    {"crop": "jute", "confidence": 1.4}
  ]
}
```

---

## Input features

| Feature | Description | Unit |
|---------|-------------|------|
| N | Nitrogen content | mg/kg |
| P | Phosphorus content | mg/kg |
| K | Potassium content | mg/kg |
| temperature | Avg temperature | °C |
| humidity | Relative humidity | % |
| ph | Soil pH | — |
| rainfall | Annual rainfall | mm |

---

## Tech stack

`Python` · `Scikit-learn` · `Django` · `Pandas` · `NumPy` · `Joblib`

---

## Author

**Kushmitha Janapamula** — [Portfolio](https://kushmitha-janapamula.netlify.app) · [LinkedIn](https://linkedin.com/in/kushmitha-janapamula) · [GitHub](https://github.com/KushmithaJ)
