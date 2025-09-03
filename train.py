# установка зависимостей:
# pip install -r requirements.txt

# запуск train.py прямо в VSCode

# UI mlflow через CLI в корне проекта:
# mlflow ui


import mlflow
import joblib

from pathlib import Path
import logging
import os

import pandas as pd
import numpy as np
import random

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_percentage_error, root_mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor

from sample_submission import MRegressionBoosting



SEED = 42
BASE_DIR: Path = Path(__file__).resolve().parent

os.chdir(BASE_DIR)

np.random.seed(SEED)
random.seed(SEED)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

mlflow.set_tracking_uri(f"file:///{BASE_DIR.as_posix()}/mlruns")
mlflow.set_experiment("boosting_with_huber")






df: pd.DataFrame = pd.read_csv('task_data.csv')
X, y = df.drop(columns=['Petrol_Consumption']), df['Petrol_Consumption']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    shuffle=True,
    random_state=SEED
    )


tree_params = {
    "max_depth": 3,               
    "random_state": 42             
}

model = MRegressionBoosting(base_learner=DecisionTreeRegressor, 
                            base_learner_params=tree_params, 
                            alpha=0.9, 
                            n_estimators=20)


with mlflow.start_run():
    mlflow.log_param('base_learner', model.base_learner)
    mlflow.log_param('base_learner_params', model.base_learner_params)
    mlflow.log_param('alpha', model.alpha)
    mlflow.log_param('n_estimators', model.n_estimators)
    mlflow.log_param('lr', model.lr)



    model.fit(X_train, y_train) # пока просто без кросс валидаций 

    mape_test: float = mean_absolute_percentage_error(y_test, model.predict(X_test))
    mape_train: float = mean_absolute_percentage_error(y_train, model.predict(X_train))

    rmse_test: float = root_mean_squared_error(y_test, model.predict(X_test))
    rmse_train: float = root_mean_squared_error(y_train, model.predict(X_train))

    r2_test: float = r2_score(y_test, model.predict(X_test))
    r2_train: float = r2_score(y_train, model.predict(X_train))

    mlflow.log_metric('MAPE_test', mape_test)
    mlflow.log_metric('MAPE_train', mape_train)
    mlflow.log_metric('RMSE_test', rmse_test)
    mlflow.log_metric('RMSE_train', rmse_train)
    mlflow.log_metric('R2_test', r2_test)
    mlflow.log_metric('R2_train', r2_train)



    logging.info(f'\n\nMAPE on test: {mape_test:.2f}\n'
                f'MAPE on train: {mape_train:.2f} \n\n'
                f'RMSE on train: {rmse_train:.2f}\n'
                f'RMSE on test: {rmse_test:.2f}\n\n'
                f'R2 on train: {r2_train:.2f}\n'
                f'R2 on test: {r2_test:.2f}\n\n')


    joblib.dump(model, "boosting.pkl")
    mlflow.log_artifact("boosting.pkl")

# тут будет оверфит (видно по разности метрик на тесте и трейне, ну и особенно r2 зашкаливает)