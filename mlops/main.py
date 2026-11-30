from src.data_ingestion import data_ingestion
from src.data_preprocessing import data_preprocessing
from src.logger import logger

def main() :
    # Step 1 : Data Ingestion
    df = data_ingestion()

    # Step 2 : Data Preprocessing
    X_train_resample,X_test_transform,y_train_resample,y_test = data_preprocessing(df)

main()