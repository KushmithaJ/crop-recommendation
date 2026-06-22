from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
import joblib
import json
import numpy as np
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE, "model", "saved", "crop_model.pkl")
ENCODER_PATH = os.path.join(BASE, "model", "saved", "label_encoder.pkl")
METRICS_PATH = os.path.join(BASE, "model", "saved", "metrics.json")

_model = None
_encoder = None
_metrics = None

def load_artifacts():
    global _model, _encoder, _metrics
    if _model is None and os.path.exists(MODEL_PATH):
        _model = joblib.load(MODEL_PATH)
        _encoder = joblib.load(ENCODER_PATH)
        with open(METRICS_PATH) as f:
            _metrics = json.load(f)

load_artifacts()

FEATURE_KEYS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


def index(request):
    return render(request, "app/index.html", {"metrics": _metrics})


@csrf_exempt
@require_http_methods(["POST"])
def predict(request):
    try:
        data = json.loads(request.body)
        features = [float(data[k]) for k in FEATURE_KEYS]
    except (KeyError, ValueError) as e:
        return JsonResponse({"error": f"Missing or invalid field: {e}"}, status=400)

    if _model is None:
        return JsonResponse({"error": "Model not loaded. Run model/train.py first."}, status=503)

    X = np.array(features).reshape(1, -1)
    probs = _model.predict_proba(X)[0]
    top3_idx = np.argsort(probs)[::-1][:3]
    top3 = [
        {"crop": _encoder.classes_[i], "confidence": round(float(probs[i]) * 100, 1)}
        for i in top3_idx
    ]

    return JsonResponse({
        "recommended_crop": top3[0]["crop"],
        "confidence": top3[0]["confidence"],
        "top_3": top3,
        "input": dict(zip(FEATURE_KEYS, features)),
    })


def health(request):
    return JsonResponse({
        "status": "ok",
        "model_loaded": _model is not None,
        "crops_supported": len(_metrics["crops"]) if _metrics else 0,
    })
