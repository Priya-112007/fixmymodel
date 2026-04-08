from ml.compare import get_model


def train_model(X, y, model_name="RandomForest"):
    model = get_model(model_name)
    model.fit(X, y)
    return model
