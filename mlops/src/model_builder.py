from src.logger import logger
from flaml import AutoML
from pathlib import Path

# Define path lib
path_lib = Path(__file__).parent.parent

# Define logs in log folder
path_root = path_lib/'logs'

def model_build(X_train_resample,X_test_transform,y_train_resample,y_test):

    automl = AutoML()

    automl_settings = {
        "time_budget": 60,
    "metric": 'accuracy',
    "task": 'classification',
    "log_file_name": path_root/'flaml.log'
    }

    automl.fit(X_train_resample,y_train_resample,
    **automl_settings)

    return automl


    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    