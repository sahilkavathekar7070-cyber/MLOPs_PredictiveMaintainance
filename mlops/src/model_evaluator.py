from src.logger import logger
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score

def model_evaluate(X_train_resample,X_test_transform,
                    y_train_resample,y_test,automl,y_pred) :
    
    logger.info(f'Model Evaluation Started.....')

    report = classification_report(y_test,y_pred)
    conf_matrix = confusion_matrix(y_test,y_pred)

    logger.info(f'Classification Report : \n{report}')
    logger.info(f'Confusion Matrix : \n{conf_matrix}')

    logger.info(f'Model Evaluation Completed.....')

    return report,conf_matrix