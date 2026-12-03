from src.logger import logger
from flaml import AutoML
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

def model_builder(X_train_resample,
                y_train_resample) :
    try :
        logger.info(f'Model Building Started...')
        automl = AutoML()

        auto_settings = {
        "time_budget": 60,
        "metric": 'accuracy',
        "task": 'classification',
        "log_file_name": path_logs/'flaml.log',
        }

        automl.fit(X_train_resample,
                y_train_resample,
                **auto_settings)

        # save the best model
        path_model = path_models/'best_model.pkl'

        # Save model using pickle(Serialize)          # Serialize
        with open(path_model,'wb') as f :
            pickle.dump(automl.model,f)

        # Return
        return automl
        logger.info(f'Model Building Completed...')

    except Exception as e :
        logger.exception(f"An error occured during model building : {e}")
        raise