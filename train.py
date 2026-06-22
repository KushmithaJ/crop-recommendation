import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline
import joblib
import json
import os

CROPS = [
    "rice", "maize", "chickpea", "kidneybeans", "pigeonpeas",
    "mothbeans", "mungbean", "blackgram", "lentil", "pomegranate",
    "banana", "mango", "grapes", "watermelon", "muskmelon",
    "apple", "orange", "papaya", "coconut", "cotton", "jute", "coffee"
]

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

CROP_RANGES = {
    "N": (0, 140), "P": (5, 145), "K": (5, 205),
    "temperature": (8, 44), "humidity": (14, 100),
    "ph": (3.5, 10), "rainfall": (20, 300),
}


def generate_synthetic_data(n_samples: int = 2200) -> pd.DataFrame:
    np.random.seed(42)
    records = []
    per_crop = n_samples // len(CROPS)

    crop_profiles = {
        "rice":       dict(N=(60,100), P=(30,60),  K=(30,60),  temp=(20,28), hum=(80,95),  ph=(5.5,7.0), rain=(150,250)),
        "maize":      dict(N=(60,100), P=(30,60),  K=(15,40),  temp=(18,28), hum=(55,75),  ph=(5.5,7.5), rain=(50,100)),
        "cotton":     dict(N=(80,120), P=(30,60),  K=(30,60),  temp=(24,35), hum=(50,75),  ph=(6.0,8.0), rain=(60,110)),
        "coffee":     dict(N=(80,120), P=(20,50),  K=(20,50),  temp=(15,28), hum=(60,90),  ph=(5.5,6.5), rain=(100,200)),
        "mango":      dict(N=(15,40),  P=(10,30),  K=(15,40),  temp=(24,38), hum=(45,65),  ph=(5.5,7.5), rain=(50,100)),
    }
    default = dict(N=(20,80), P=(20,80), K=(20,80), temp=(15,35), hum=(40,90), ph=(5.0,8.0), rain=(40,200))

    for crop in CROPS:
        profile = crop_profiles.get(crop, default)
        for _ in range(per_crop):
            row = {feat: np.random.uniform(*profile.get(feat, default[feat]))
                   for feat in ["N","P","K","temp","hum","ph","rain"]}
            row = {
                "N": row["N"], "P": row["P"], "K": row["K"],
                "temperature": row["temp"], "humidity": row["hum"],
                "ph": row["ph"], "rainfall": row["rain"],
                "label": crop
            }
            records.append(row)

    df = pd.DataFrame(records)
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


def train():
    print("Generating training data...")
    df = generate_synthetic_data()

    le = LabelEncoder()
    df["label_enc"] = le.fit_transform(df["label"])

    X = df[FEATURES]
    y = df["label_enc"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    rf = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42)
    gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42)

    ensemble = VotingClassifier(
        estimators=[("rf", rf), ("gb", gb)],
        voting="soft"
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", ensemble)
    ])

    print("Training ensemble model...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    os.makedirs("model/saved", exist_ok=True)
    joblib.dump(pipeline, "model/saved/crop_model.pkl")
    joblib.dump(le, "model/saved/label_encoder.pkl")

    metrics = {
        "accuracy": round(acc, 4),
        "crops": list(le.classes_),
        "features": FEATURES,
        "crop_ranges": CROP_RANGES,
    }
    with open("model/saved/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n✅ Model saved to model/saved/")
    return pipeline, le


if __name__ == "__main__":
    train()
