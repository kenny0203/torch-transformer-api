def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_model_info(client):
    r = client.get("/model")
    assert r.status_code == 200
    body = r.json()
    assert body["n_params"] > 0
    assert body["config"]["seq_len"] == 16


def test_predict(client):
    r = client.post("/predict", json={"input_ids": [1, 5, 9]})
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_class"] in (0, 1)
    assert len(body["probabilities"]) == 2


def test_predict_batch(client):
    r = client.post("/predict/batch", json={"sequences": [[1, 5], [1, 6, 7]]})
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 2


def test_empty_input_rejected(client):
    assert client.post("/predict", json={"input_ids": []}).status_code == 422


def test_unknown_field_rejected(client):
    r = client.post("/predict", json={"input_ids": [1], "sneaky": 1})
    assert r.status_code == 422


def test_out_of_range_token(client):
    r = client.post("/predict", json={"input_ids": [1, 99999]})
    assert r.status_code == 400


def test_too_long_sequence(client):
    r = client.post("/predict", json={"input_ids": [1] * 17})
    assert r.status_code == 413


def test_openapi_schema(client):
    assert client.get("/openapi.json").status_code == 200
