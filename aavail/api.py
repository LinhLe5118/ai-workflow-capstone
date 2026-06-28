"""Flask API for AAVAIL revenue forecasting."""

from __future__ import annotations

from flask import Flask, jsonify, request

from aavail.logger import read_logs
from aavail.model import MODEL_VERSION, predict, train_models


def create_app() -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def health():
        return jsonify({"status": "ok", "model_version": MODEL_VERSION})

    @app.post("/train")
    def train():
        payload = request.get_json(silent=True) or {}
        mode = payload.get("mode", "production")
        data_dir = payload.get("data_dir", "cs-train")
        if mode not in {"production", "test"}:
            return jsonify({"error": "mode must be production or test"}), 400
        try:
            bundles = train_models(data_dir=data_dir, mode=mode)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(
            {
                "status": "trained",
                "mode": mode,
                "countries": sorted(bundles.keys()),
                "selected_models": {k: v["selected_model"] for k, v in bundles.items()},
            }
        )

    @app.get("/predict")
    def predict_endpoint():
        country = request.args.get("country", "all")
        mode = request.args.get("mode", "production")
        year = request.args.get("year")
        month = request.args.get("month")
        day = request.args.get("day")
        if not all([country, year, month, day]):
            return jsonify({"error": "country, year, month, and day are required"}), 400
        try:
            result = predict(country, year, month, day, mode=mode)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(result)

    @app.get("/logs")
    def logs():
        log_type = request.args.get("type", "predict")
        mode = request.args.get("mode", "production")
        try:
            entries = read_logs(log_type, mode=mode)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"type": log_type, "mode": mode, "logs": entries})

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
