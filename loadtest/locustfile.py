import random

from locust import HttpUser, between, task


class PredictUser(HttpUser):
    wait_time = between(0.01, 0.1)

    @task(10)
    def predict(self):
        n = random.choice([1, 1, 1, 4, 16])
        instances = [{f"f{i}": random.gauss(0, 1) for i in range(4)} for _ in range(n)]
        self.client.post("/predict", json={"instances": instances}, name=f"/predict[{n}]")

    @task(1)
    def model_info(self):
        self.client.get("/model")
