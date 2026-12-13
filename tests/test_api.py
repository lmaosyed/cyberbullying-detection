from backend.app import app

def test_prediction_and_validation():
    with app.test_client() as client:
        assert client.get('/').status_code == 200
        for payload in [{}, {"text":123}, {"text":""}, []]:
            assert client.post('/predict', json=payload).status_code == 400
        response = client.post('/predict', json={"text":"Thanks for explaining the update."})
        assert response.status_code == 200
        assert response.json['label'] in {'safe', 'toxic'}
        assert 0 <= response.json['confidence'] <= 1

def test_metrics_expose_training_sample_size():
    with app.test_client() as client:
        response = client.get('/metrics')
        assert response.status_code == 200
        assert response.json['training_rows'] > 0
