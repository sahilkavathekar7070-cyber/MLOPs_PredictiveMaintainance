from src.logger import logger
from pathlib import Path
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,classification_report,confusion_matrix

# Define the base path for project
path_lib = Path(__file__).parent.parent

# Define the path for logs and models
path_logs = path_lib/'logs'
path_models = path_lib/'models'

# Ensure directories exist
path_logs.mkdir(parents=True,exist_ok=True)
path_models.mkdir(parents=True,exist_ok=True)

def model_evaluator(y_test,y_pred) :
    try :
        logger.info(f'Model Evaluation Started....')

        accuracy = accuracy_score(y_test,y_pred)  # (actual_value,predicted_value)
        precision =precision_score(y_test,y_pred)
        recall = recall_score(y_test,y_pred)
        f1 = f1_score(y_test,y_pred)
        report = classification_report(y_test,y_pred)
        metrix = confusion_matrix(y_test,y_pred)

        logger.info(f'Model Evaluation Completed....')
        return accuracy,precision,recall,f1,report,metrix
        

    except Exception as e :
        logger.exception(f'An error occured during Model Evaluation : {e}')