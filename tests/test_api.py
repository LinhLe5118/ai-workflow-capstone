from aavail.api import create_app


def test_api_health_and_logs():
    client = create_app().test_client()
    health = client.get("/")
    assert health.status_code == 200
    assert health.get_json()["status"] == "ok"

    logs = client.get("/logs?type=predict&mode=test")
    assert logs.status_code == 200
    assert "logs" in logs.get_json()


def test_api_train_predict_test_mode():
    client = create_app().test_client()
    train = client.post("/train", json={"mode": "test"})
    assert train.status_code == 200
    assert "all" in train.get_json()["countries"]

    pred = client.get("/predict?country=all&year=2019&month=07&day=01&mode=test")
    assert pred.status_code == 200
    assert pred.get_json()["prediction"] >= 0
