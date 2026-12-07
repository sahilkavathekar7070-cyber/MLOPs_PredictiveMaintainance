
from src.logger import logger
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer, KNNImputer
from imblearn.over_sampling import SMOTE
from pathlib import Path
import pickle
import json

# Define base path
path_lib = Path(__file__).resolve().parent.parent

# Define paths
path_logs = path_lib / "logs"
path_models = path_lib / "models"

# Create directories
path_logs.mkdir(parents=True, exist_ok=True)
path_models.mkdir(parents=True, exist_ok=True)


def data_preprocessing(df):
    try:
        logger.info('Data Preprocessing Started......')

        # Step1: Drop duplicates
        df.drop_duplicates(inplace=True)

        logger.info(f'After dropping duplicated values: {df.shape}')

        # Step2: Split dataset into X and y
        X = df.drop(columns=[
            'record_id', 'timestamp',
            'mine_id', 'conveyor_id',
            'idler_id', 'failure_within_7_days'
        ])

        Path("models").mkdir(exist_ok=True)

        with open("models/feature_columns.json", "w") as file:
            json.dump(
                X.columns.tolist(),
                file,
                indent=4
            )

        y = df['failure_within_7_days']

        logger.info(
            f"Independent Columns [X]: {X.columns.tolist()} | "
            f"Target Column [y]: {y.name}"
        )

        # Step3: Train test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.3,
            random_state=1
        )

        logger.info(
            f'Train data: {X_train.shape} | Test data: {X_test.shape}'
        )

        # Step4: Separate numerical and categorical columns
        numerical_col = X_train.select_dtypes(
            exclude='object'
        ).columns

        categorical_col = X_train.select_dtypes(
            include='object'
        ).columns

        # Step5: Numerical pipeline
        numerical_pipeline = Pipeline([
            ('impute', KNNImputer()),
            ('Scaling', MinMaxScaler())
        ])

        # Step6: Categorical pipeline
        categorical_pipeline = Pipeline([
            ('impute', SimpleImputer(strategy='most_frequent')),
            ('encode', OneHotEncoder(handle_unknown='ignore'))
        ])

        # Step7: Column transformer
        transformer = ColumnTransformer([
            ('numerical_pipeline', numerical_pipeline, numerical_col),
            ('categorical_pipeline', categorical_pipeline, categorical_col)
        ])

        # Step8: Fit transformer on training data
        X_train_transform = transformer.fit_transform(X_train)

        # Step9: Transform testing data
        X_test_transform = transformer.transform(X_test)

        # Step10: Save fitted transformer
        transformer_path = path_models / "transformer.pkl"

        with open(transformer_path, "wb") as f:
            pickle.dump(transformer, f)

        logger.info('Fitted transformer saved successfully.')

        # Step11: Apply SMOTE
        sm = SMOTE(random_state=1)

        X_train_resample, y_train_resample = sm.fit_resample(
            X_train_transform,
            y_train
        )

        logger.info(
            f'Before balance: {y_train.shape} | '
            f'After balance: {y_train_resample.shape}'
        )

        logger.info('Data Preprocessing Completed Successfully...')

        return (
            X_train_resample,
            X_test_transform,
            y_train_resample,
            y_test
        )

    except Exception as e:
        logger.exception(f'The Exception occurs: {e}')
        raise
