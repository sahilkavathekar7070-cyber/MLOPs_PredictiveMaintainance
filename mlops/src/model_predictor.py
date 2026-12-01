from src.logger import logger


def model_predict(X_train_resample,X_test_transform,
                y_train_resample,y_test,automl):

    logger.info(f'Model Prediction Started......')

    y_pred = automl.predict(X_test_transform)

    logger.info(f'Model Prediction Completed......')
    return y_pred

