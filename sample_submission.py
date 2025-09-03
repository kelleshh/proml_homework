import numpy as np
import pandas as pd
from typing import Type
from sklearn.tree import DecisionTreeRegressor
from scipy.optimize import minimize_scalar

class MRegressionBoosting:
    def __init__(self, 
                 base_learner: Type[DecisionTreeRegressor],
                 base_learner_params: dict,
                 alpha: float = 0.9, 
                 lr: float = 0.1,
                 n_estimators: int = 10):
        self.base_learner = base_learner  # Базовый алгоритм 
        self.base_learner_params = base_learner_params # Параметры базовой модели
        self.alpha = alpha  # Квантильный уровень для вычисления дельты
        self.n_estimators = n_estimators  # Количество базовых моделей
        self.lr = lr # Шаг обучения
        self.base_learners = []  # Список для хранения базовых моделей
        self.initial_prediction = None # Начальное предсказание y
        self.betas = [] # Список с коэффициентами 

    def huber_loss(self, y: np.ndarray, f_x: np.ndarray, delta: float) ->  np.ndarray:
        '''
        Computes huber_loss for np.ndarrays of targets (y) and predictions of previous model (f_x) with float delta parameter.
        Returns loss_array as array of Huber losses.
        '''
        errors = y - f_x
        loss_array = np.where(
            np.abs(errors) <= delta,
            0.5 * errors**2,
            delta * np.abs(errors) - 0.5 * delta**2
        )

        return loss_array
    
    # Производная Huber loss
    def huber_loss_derivative(self, y: np.ndarray, f_x: np.ndarray, delta: float) ->  np.ndarray:
        '''
        Computes Huber loss partial derivative by prediction for each target value of y and previous model's prediction of f_x taking into account the delta.
        Returns np.ndarray of Huber loss derivatives
        '''
        errors = y - f_x
        loss_derivatives_array = np.where(
            np.abs(errors) <= delta,
            -errors,
            -delta * np.sign(errors)
        )

        return loss_derivatives_array
    
    # Вычисляем квантиль для заданного уровня self.alpha
    def compute_delta(self, residuals: np.ndarray) -> float:
        '''
        Computes alpha-quantile by self.alpha for error residuals.
        Returns float delta value.
        '''
        return float(np.quantile(np.abs(residuals), self.alpha))



    # Расситываем коэффициент, с которым нужно добавить новую модель
    def compute_optimal_b(self, y: np.ndarray, F_m: np.ndarray, current_prediction: np.ndarray) -> float:
        def objective_function(b):
            updated_prediction = F_m + self.lr * b * current_prediction
            return np.sum(self.huber_loss(y, updated_prediction, self.compute_delta(y - F_m)))
        
        result = minimize_scalar(objective_function, bounds=(0, 2), method='bounded')
        return result.x

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        self.initial_prediction = y.mean()
        F_m: np.ndarray = np.full(y.shape, self.initial_prediction)

        for _ in range(1, self.n_estimators+1):

            residuals: np.ndarray = np.array(y - F_m)
            delta: float = self.compute_delta(residuals)
            grad: np.ndarray = self.huber_loss_derivative(np.array(y), F_m, delta)

            model = self.base_learner(**self.base_learner_params)
            model.fit(X, -grad)
            current_prediction: np.ndarray = model.predict(X)

            beta: float = self.compute_optimal_b(np.array(y), F_m, current_prediction)

            # Update current ensemlbe prediction:
            F_m = F_m + self.lr * beta * current_prediction

            self.base_learners.append(model)
            self.betas.append(beta)

    def predict(self, X: pd.DataFrame) ->  np.ndarray:
        F_m: np.ndarray = np.full(X.shape[0], self.initial_prediction)

        for model, beta in zip(self.base_learners, self.betas):
            F_m += self.lr * model.predict(X) * beta
        return F_m