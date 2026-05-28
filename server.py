from flask import Flask, request, jsonify
from catboost import CatBoostRegressor
import pandas as pd
import json

app = Flask(__name__)

MODEL_PATH = "production_model/catboost_real_estate_model.cbm"
METADATA_PATH = "production_model/model_metadata.json"

model = CatBoostRegressor()
model.load_model(MODEL_PATH)

with open(METADATA_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

FEATURES = metadata["features"]
NUM_COLS = metadata["num_cols"]
CAT_COLS = metadata["cat_cols"]
BINARY_COLS = metadata["binary_cols"]


def prepare_input(data):
    df_input = pd.DataFrame([data])

    missing_features = [col for col in FEATURES if col not in df_input.columns]

    if missing_features:
        raise ValueError(f"Missing features: {missing_features}")

    df_input = df_input[FEATURES]

    for col in NUM_COLS:
        df_input[col] = pd.to_numeric(df_input[col], errors="coerce")

    for col in BINARY_COLS:
        df_input[col] = pd.to_numeric(df_input[col], errors="coerce").astype("int8")

    for col in CAT_COLS:
        df_input[col] = df_input[col].astype(str)

    if df_input[NUM_COLS + BINARY_COLS].isnull().any().any():
        raise ValueError("Numeric or binary features contain invalid values.")

    return df_input


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model": metadata["model_name"]
    })


@app.route("/features", methods=["GET"])
def features():
    return jsonify({
        "features": FEATURES,
        "num_cols": NUM_COLS,
        "cat_cols": CAT_COLS,
        "binary_cols": BINARY_COLS
    })


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if data is None:
            return jsonify({"error": "Empty JSON body."}), 400

        X = prepare_input(data)

        prediction = model.predict(X)[0]

        return jsonify({
            "predicted_price": round(float(prediction), 2)
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 400


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )