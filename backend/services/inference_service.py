class InferenceService:
    def __init__(self, model_service):
        self.models = model_service

    def predict(self, image):
        return