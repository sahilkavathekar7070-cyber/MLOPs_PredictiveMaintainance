from src.logger import logger
from pathlib import Path
import pickle
import joblib

# Define the base path for project
path_lib = Path(__file__).parent.parent

# Define the path for logs and models
path_logs = path_lib/'logs'
path_models = path_lib/'models'

# Ensure directories exist
path_logs.mkdir(parents=True,exist_ok=True)
path_models.mkdir(parents=True,exist_ok=True)

def model_predictor(X_test_transform,model_path = path_models) :
    try :
        logger.info(f'Model Prediction Started....')
        # Deserialize the best model from the saved file          # Deserialize
        with open(model_path/'best_model.pkl','rb') as f :
            automl = pickle.load(f)

        y_pred = automl.predict(X_test_transform)

        logger.info(f'Model Prediction Completed....')
        return y_pred
        
    except Exception as e:
        logger.exception(f'An error occured during Model Prediction : {e}')
        raise