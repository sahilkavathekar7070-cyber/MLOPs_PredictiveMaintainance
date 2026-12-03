from src.logger import logger
from src.data_ingestion import data_ingestion
from src.data_preprocessing import data_preprocessing
from src.model_builder import model_builder
from src.model_predictor import model_predictor
from src.model_evaluator import model_evaluator


def main() :
    try :
        # Step 1 : Data Ingestion
        df = data_ingestion()

        # Step 2 : Data Preprocessing
        X_train_resample,X_test_transform,y_train_resample,y_test = data_preprocessing(df)

        # Step 3 : Model build
        automl = model_builder(X_train_resample,y_train_resample)
        

        # Step 4 : Model Prediction
        y_pred = model_predictor(X_test_transform)

        # Step 5 : Model Evaluation
        accuracy,precision,recall,f1,report,metrix = model_evaluator(y_test,y_pred)

    except Exception as e :
        logger.exception(f'An error occured in MLOps pipeline : {e}')
        raise
main()