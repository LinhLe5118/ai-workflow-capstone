from pathlib import Path

from aavail.model import predict, train_models


def test_train_and_predict_use_test_model_dir(tmp_path: Path):
    bundles = train_models("cs-train", mode="test", model_dir=tmp_path)
    assert "all" in bundles
    assert (tmp_path / "test" / "all.joblib").exists()
    result = predict("all", "2019", "07", "01", mode="test", model_dir=tmp_path)
    assert result["country"] == "all"
    assert result["prediction"] >= 0
    assert not (tmp_path / "production" / "all.joblib").exists()
