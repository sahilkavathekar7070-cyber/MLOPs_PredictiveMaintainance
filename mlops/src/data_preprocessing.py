from src.logger import logger 
from sklearn.model_selection import train_test_split 
from sklearn.pipeline import Pipeline 
from sklearn.compose import ColumnTransformer 
from sklearn.preprocessing import MinMaxScaler,OneHotEncoder
from sklearn.impute import SimpleImputer,KNNImputer 
from imblearn.over_sampling import SMOTE

def data_preprocessing(df):
    try:
        logger.info('Data Preprocessing Started......')
        # Step1: Drop the duplicated values 
        df.drop_duplicates(inplace = True)
        logger.info(f'After dropping duplicated values: {df.shape} ')
        
        # Step2: Feature Engineering(Optional)**
        
        # Step3: Split the dataset into X and y 
        X = df.drop(columns = ['record_id', 'timestamp', 
                               'mine_id', 'conveyor_id', 
                               'idler_id','failure_within_7_days'])
        y = df['failure_within_7_days']
        
        logger.info(f"Independent Columns [X]: {X.columns.tolist()} | Target Column [y]: {y.name}")

        
        # Step4: Split the dataset into train and test
        X_train,X_test,y_train,y_test = train_test_split(X,y,
                                                         test_size = 0.3,
                                                         random_state = 1)
        
        logger.info(f'After data split into train and test : the train data --> {X_train.shape} | test data --> {X_test.shape}')
        # Step5: Segregate categorical and numerical columns
        numerical_col = X_train.select_dtypes(exclude = 'object').columns 
        categorical_col = X_train.select_dtypes(include = 'object').columns
        
        # Step6: Build numerical_pipeline
        numerical_pipeline = Pipeline([('impute',KNNImputer()),
                                       ('Scaling',MinMaxScaler())])
        
        # Step7: Build categorical_pipeline
        categorical_pipeline = Pipeline([('impute',SimpleImputer(strategy = 'most_frequent')),
                                         ('encode',OneHotEncoder(handle_unknown='ignore'))])
        
        # Step8: Use ColumnTransformer to concat numerical_pipeline and categorical_pipeline
        transformer = ColumnTransformer([('numerical_pipeline',numerical_pipeline,numerical_col),
                                         ('categorical_pipeline',categorical_pipeline,categorical_col)])
        
        # Step9: Fit the transformer on train and test data
        X_train_transform = transformer.fit_transform(X_train) # Seen Data
        X_test_transform = transformer.transform(X_test)       # Unseen Data
        
        # Step10: Use target column balance technique: SMOTE (over sampling technique)
        sm = SMOTE(random_state = 1)
        X_train_resample,y_train_resample = sm.fit_resample(X_train_transform,y_train)
        
        logger.info(f'Before balance the target column: {y_train.shape} | After Balance the target column : {y_train_resample.shape}')
        
        # Step11: Return train and test values 
        
        logger.info('Data Preprocessing Completed Successfully...')
        return X_train_resample,X_test_transform,y_train_resample,y_test
        
    except Exception as e:
        logger.exception(f'The Exception occurs {e}....')
    raise 

    