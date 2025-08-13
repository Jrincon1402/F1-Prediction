"""
Sistema Modular de CatBoost con Optimización Automática de Hiperparámetros
Autor: Sistema automatizado para análisis de CatBoost
Descripción: Sistema completo con optimización automática/manual de hiperparámetros,
            Pool de datos, manejo automático de características categóricas y visualizaciones especializadas
"""

import pandas as pd
import numpy as np
from catboost import CatBoostRegressor, Pool
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import warnings
import os
from pathlib import Path
import time
from datetime import datetime
from scipy import stats
from sklearn.model_selection import train_test_split
import json
warnings.filterwarnings('ignore')

try:
    import optuna
    from optuna.integration import OptunaSearchCV
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False

class CatBoostSystem:
    """
    Sistema completo de CatBoost con optimización automática de hiperparámetros,
    Pool de datos y funcionalidades avanzadas de análisis.
    """
    
    def __init__(self):
        self.model = None
        self.best_params = None
        self.feature_names = None
        self.target_name = None
        self.categorical_features = None
        self.categorical_features_indices = None
        self.is_trained = False
        self.optimization_history = None
        self.feature_importance = None
        self.optimization_time = None
        self.training_history = None
        self.train_pool = None
        self.test_pool = None
        
    def detect_categorical_features(self, X_train):
        """
        Detecta automáticamente las características categóricas.
        
        Parameters:
        -----------
        X_train : pd.DataFrame
            Características de entrenamiento
            
        Returns:
        --------
        tuple : (lista_nombres, lista_indices)
        """
        categorical_features = []
        categorical_indices = []
        
        for i, col in enumerate(X_train.columns):
            if X_train[col].dtype == 'object' or X_train[col].dtype.name == 'category':
                categorical_features.append(col)
                categorical_indices.append(i)
            elif X_train[col].dtype in ['int64', 'int32'] and X_train[col].nunique() < 20:
                # Considerar características enteras con pocos valores únicos como categóricas
                categorical_features.append(col)
                categorical_indices.append(i)
        
        return categorical_features, categorical_indices
    
    def create_pools(self, X_train, y_train, X_test=None, y_test=None):
        """
        Crea Pool objects de CatBoost para entrenamiento y prueba.
        
        Parameters:
        -----------
        X_train : pd.DataFrame
            Características de entrenamiento
        y_train : pd.Series
            Variable objetivo de entrenamiento
        X_test : pd.DataFrame, optional
            Características de prueba
        y_test : pd.Series, optional
            Variable objetivo de prueba
            
        Returns:
        --------
        tuple : (train_pool, test_pool)
        """
        self.train_pool = Pool(
            data=X_train,
            label=y_train,
            cat_features=self.categorical_features_indices,
            feature_names=list(X_train.columns)
        )
        
        if X_test is not None and y_test is not None:
            self.test_pool = Pool(
                data=X_test,
                label=y_test,
                cat_features=self.categorical_features_indices,
                feature_names=list(X_test.columns)
            )
        elif X_test is not None:
            self.test_pool = Pool(
                data=X_test,
                cat_features=self.categorical_features_indices,
                feature_names=list(X_test.columns)
            )
        else:
            self.test_pool = None
            
        return self.train_pool, self.test_pool
    
    def get_hyperparameter_space(self, mode='balanced'):
        """
        Define el espacio de búsqueda de hiperparámetros según el modo.
        
        Parameters:
        -----------
        mode : str
            Modo de optimización ('fast', 'balanced', 'exhaustive')
            
        Returns:
        --------
        dict : Espacio de hiperparámetros
        """
        if mode == 'fast':
            return {
                'iterations': [100, 200],
                'depth': [4, 6, 8],
                'learning_rate': [0.1, 0.05],
                'l2_leaf_reg': [1, 3, 5],
                'bagging_temperature': [0, 1],
                'random_strength': [1, 5]
            }
        elif mode == 'balanced':
            return {
                'iterations': [100, 200, 500],
                'depth': [4, 6, 8, 10],
                'learning_rate': [0.01, 0.05, 0.1],
                'l2_leaf_reg': [1, 3, 5, 10],
                'bagging_temperature': [0, 1, 5],
                'random_strength': [1, 5, 10]
            }
        elif mode == 'exhaustive':
            return {
                'iterations': [100, 200, 500, 1000],
                'depth': [4, 6, 8, 10, 12],
                'learning_rate': [0.01, 0.03, 0.05, 0.1],
                'l2_leaf_reg': [1, 3, 5, 10, 20],
                'bagging_temperature': [0, 1, 5, 10],
                'random_strength': [1, 5, 10, 20]
            }
        else:
            raise ValueError("Mode debe ser 'fast', 'balanced' o 'exhaustive'")
    
    def get_optuna_space(self, trial, mode='balanced'):
        """
        Define el espacio de búsqueda para Optuna.
        
        Parameters:
        -----------
        trial : optuna.Trial
            Trial de Optuna
        mode : str
            Modo de optimización
            
        Returns:
        --------
        dict : Parámetros sugeridos por Optuna
        """
        if mode == 'fast':
            return {
                'iterations': trial.suggest_int('iterations', 100, 200, step=50),
                'depth': trial.suggest_int('depth', 4, 8),
                'learning_rate': trial.suggest_float('learning_rate', 0.05, 0.1),
                'l2_leaf_reg': trial.suggest_int('l2_leaf_reg', 1, 5),
                'bagging_temperature': trial.suggest_float('bagging_temperature', 0, 1),
                'random_strength': trial.suggest_int('random_strength', 1, 5)
            }
        elif mode == 'balanced':
            return {
                'iterations': trial.suggest_int('iterations', 100, 500, step=50),
                'depth': trial.suggest_int('depth', 4, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
                'l2_leaf_reg': trial.suggest_int('l2_leaf_reg', 1, 10),
                'bagging_temperature': trial.suggest_float('bagging_temperature', 0, 5),
                'random_strength': trial.suggest_int('random_strength', 1, 10)
            }
        else:  # exhaustive
            return {
                'iterations': trial.suggest_int('iterations', 100, 1000, step=50),
                'depth': trial.suggest_int('depth', 4, 12),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
                'l2_leaf_reg': trial.suggest_int('l2_leaf_reg', 1, 20),
                'bagging_temperature': trial.suggest_float('bagging_temperature', 0, 10),
                'random_strength': trial.suggest_int('random_strength', 1, 20)
            }
    
    def validate_inputs(self, X_train, X_test, y_train, y_test):
        """
        Valida que los inputs sean correctos y consistentes.
        
        Parameters:
        -----------
        X_train, X_test : pd.DataFrame
            Características de entrenamiento y prueba
        y_train, y_test : pd.Series
            Variable objetivo de entrenamiento y prueba
            
        Returns:
        --------
        bool : True si todas las validaciones pasan
        """
        validations = []
        
        # Validar tipos
        if not isinstance(X_train, pd.DataFrame):
            validations.append("X_train debe ser un DataFrame")
        if not isinstance(X_test, pd.DataFrame):
            validations.append("X_test debe ser un DataFrame")
        if not isinstance(y_train, pd.Series):
            validations.append("y_train debe ser una Series")
        if not isinstance(y_test, pd.Series):
            validations.append("y_test debe ser una Series")
            
        if validations:
            raise ValueError(f"Errores de validación: {validations}")
            
        # Validar dimensiones
        if X_train.shape[1] != X_test.shape[1]:
            raise ValueError("X_train y X_test deben tener el mismo número de características")
            
        if X_train.shape[0] != y_train.shape[0]:
            raise ValueError("X_train y y_train deben tener el mismo número de muestras")
            
        if X_test.shape[0] != y_test.shape[0]:
            raise ValueError("X_test y y_test deben tener el mismo número de muestras")
            
        # Validar valores nulos (CatBoost puede manejar algunos nulos)
        if X_train.isnull().all().any():
            raise ValueError("X_train contiene columnas completamente nulas")
        if X_test.isnull().all().any():
            raise ValueError("X_test contiene columnas completamente nulas")
        if y_train.isnull().any():
            raise ValueError("y_train contiene valores nulos")
        if y_test.isnull().any():
            raise ValueError("y_test contiene valores nulos")
            
        return True
    
    def optimize_hyperparameters_grid(self, X_train, y_train, cv_folds=5, mode='balanced', 
                                     scoring='neg_mean_squared_error', n_jobs=-1):
        """
        Optimiza hiperparámetros usando GridSearchCV.
        
        Parameters:
        -----------
        X_train : pd.DataFrame
            Características de entrenamiento
        y_train : pd.Series
            Variable objetivo de entrenamiento
        cv_folds : int
            Número de folds para validación cruzada
        mode : str
            Modo de optimización ('fast', 'balanced', 'exhaustive')
        scoring : str
            Métrica de evaluación
        n_jobs : int
            Número de trabajos paralelos
            
        Returns:
        --------
        dict : Mejores hiperparámetros encontrados
        """
        print(f"🔍 Iniciando optimización con GridSearchCV (modo: {mode})...")
        start_time = time.time()
        
        param_grid = self.get_hyperparameter_space(mode)
        
        # Calcular número total de combinaciones
        total_combinations = 1
        for param_values in param_grid.values():
            total_combinations *= len(param_values)
        
        print(f"   📊 Evaluando {total_combinations} combinaciones con {cv_folds}-fold CV")
        
        # Configurar parámetros base de CatBoost
        base_params = {
            'loss_function': 'RMSE',
            'eval_metric': 'RMSE',
            'random_seed': 42,
            'verbose': False,
            'allow_writing_files': False
        }
        
        catboost = CatBoostRegressor(**base_params)
        grid_search = GridSearchCV(
            catboost, param_grid, cv=cv_folds, scoring=scoring,
            n_jobs=n_jobs, verbose=0
        )
        
        # Crear pool para el ajuste
        train_pool = Pool(X_train, y_train, cat_features=self.categorical_features_indices)
        grid_search.fit(train_pool)
        
        self.optimization_time = time.time() - start_time
        self.best_params = grid_search.best_params_
        self.best_params.update(base_params)
        self.optimization_history = {
            'method': 'GridSearchCV',
            'best_score': grid_search.best_score_,
            'total_combinations': total_combinations,
            'cv_folds': cv_folds,
            'time_seconds': self.optimization_time
        }
        
        print(f"   ✅ Optimización completada en {self.optimization_time:.2f} segundos")
        print(f"   🎯 Mejor score: {grid_search.best_score_:.4f}")
        
        return self.best_params
    
    def optimize_hyperparameters_random(self, X_train, y_train, cv_folds=5, mode='balanced',
                                       scoring='neg_mean_squared_error', n_iter=100, n_jobs=-1):
        """
        Optimiza hiperparámetros usando RandomizedSearchCV.
        
        Parameters:
        -----------
        X_train : pd.DataFrame
            Características de entrenamiento
        y_train : pd.Series
            Variable objetivo de entrenamiento
        cv_folds : int
            Número de folds para validación cruzada
        mode : str
            Modo de optimización
        scoring : str
            Métrica de evaluación
        n_iter : int
            Número de iteraciones aleatorias
        n_jobs : int
            Número de trabajos paralelos
            
        Returns:
        --------
        dict : Mejores hiperparámetros encontrados
        """
        print(f"🎲 Iniciando optimización con RandomizedSearchCV (modo: {mode})...")
        start_time = time.time()
        
        param_distributions = self.get_hyperparameter_space(mode)
        
        print(f"   📊 Evaluando {n_iter} combinaciones aleatorias con {cv_folds}-fold CV")
        
        # Configurar parámetros base de CatBoost
        base_params = {
            'loss_function': 'RMSE',
            'eval_metric': 'RMSE',
            'random_seed': 42,
            'verbose': False,
            'allow_writing_files': False
        }
        
        catboost = CatBoostRegressor(**base_params)
        random_search = RandomizedSearchCV(
            catboost, param_distributions, cv=cv_folds, scoring=scoring,
            n_iter=n_iter, n_jobs=n_jobs, random_state=42, verbose=0
        )
        
        # Crear pool para el ajuste
        train_pool = Pool(X_train, y_train, cat_features=self.categorical_features_indices)
        random_search.fit(train_pool)
        
        self.optimization_time = time.time() - start_time
        self.best_params = random_search.best_params_
        self.best_params.update(base_params)
        self.optimization_history = {
            'method': 'RandomizedSearchCV',
            'best_score': random_search.best_score_,
            'total_iterations': n_iter,
            'cv_folds': cv_folds,
            'time_seconds': self.optimization_time
        }
        
        print(f"   ✅ Optimización completada en {self.optimization_time:.2f} segundos")
        print(f"   🎯 Mejor score: {random_search.best_score_:.4f}")
        
        return self.best_params
    
    def optimize_hyperparameters_optuna(self, X_train, y_train, cv_folds=5, mode='balanced',
                                       scoring='neg_mean_squared_error', n_trials=100, timeout=None):
        """
        Optimiza hiperparámetros usando Optuna (optimización bayesiana).
        
        Parameters:
        -----------
        X_train : pd.DataFrame
            Características de entrenamiento
        y_train : pd.Series
            Variable objetivo de entrenamiento
        cv_folds : int
            Número de folds para validación cruzada
        mode : str
            Modo de optimización
        scoring : str
            Métrica de evaluación
        n_trials : int
            Número de trials para Optuna
        timeout : int, optional
            Tiempo límite en segundos
            
        Returns:
        --------
        dict : Mejores hiperparámetros encontrados
        """
        if not OPTUNA_AVAILABLE:
            raise ImportError("Optuna no está disponible. Instala con: pip install optuna")
        
        print(f"🧠 Iniciando optimización bayesiana con Optuna (modo: {mode})...")
        start_time = time.time()
        
        def objective(trial):
            params = self.get_optuna_space(trial, mode)
            params.update({
                'loss_function': 'RMSE',
                'eval_metric': 'RMSE',
                'random_seed': 42,
                'verbose': False,
                'allow_writing_files': False
            })
            
            catboost = CatBoostRegressor(**params)
            
            # Usar CatBoost con Pool para validación cruzada
            from sklearn.model_selection import KFold
            kfold = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
            scores = []
            
            for train_idx, val_idx in kfold.split(X_train):
                X_fold_train, X_fold_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                y_fold_train, y_fold_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
                
                train_pool_fold = Pool(X_fold_train, y_fold_train, cat_features=self.categorical_features_indices)
                val_pool_fold = Pool(X_fold_val, y_fold_val, cat_features=self.categorical_features_indices)
                
                catboost.fit(train_pool_fold, eval_set=val_pool_fold, verbose=False)
                y_pred = catboost.predict(val_pool_fold)
                
                if 'r2' in scoring:
                    score = r2_score(y_fold_val, y_pred)
                else:  # neg_mean_squared_error
                    score = -mean_squared_error(y_fold_val, y_pred)
                
                scores.append(score)
            
            return np.mean(scores)
        
        # Configurar Optuna para minimizar el output (ya que usamos neg_mean_squared_error)
        direction = 'maximize' if 'r2' in scoring else 'minimize' if 'neg_' in scoring else 'maximize'
        
        print(f"   🧠 Evaluando {n_trials} trials con optimización bayesiana ({cv_folds}-fold CV)")
        
        # Silenciar logs de Optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        
        study = optuna.create_study(direction=direction)
        study.optimize(objective, n_trials=n_trials, timeout=timeout)
        
        self.optimization_time = time.time() - start_time
        self.best_params = study.best_params
        self.best_params.update({
            'loss_function': 'RMSE',
            'eval_metric': 'RMSE',
            'random_seed': 42,
            'verbose': False,
            'allow_writing_files': False
        })
        
        self.optimization_history = {
            'method': 'Optuna',
            'best_score': study.best_value,
            'total_trials': len(study.trials),
            'cv_folds': cv_folds,
            'time_seconds': self.optimization_time,
            'direction': direction
        }
        
        print(f"   ✅ Optimización completada en {self.optimization_time:.2f} segundos")
        print(f"   🎯 Mejor score: {study.best_value:.4f}")
        
        return self.best_params
    
    def train_model(self, X_train, y_train, X_val=None, y_val=None, hyperparameters=None, 
                   early_stopping_rounds=100, verbose_eval=False):
        """
        Entrena el modelo de CatBoost con early stopping.
        
        Parameters:
        -----------
        X_train : pd.DataFrame
            Características de entrenamiento
        y_train : pd.Series
            Variable objetivo de entrenamiento
        X_val : pd.DataFrame, optional
            Características de validación para early stopping
        y_val : pd.Series, optional
            Variable objetivo de validación
        hyperparameters : dict, optional
            Hiperparámetros específicos
        early_stopping_rounds : int
            Número de rondas para early stopping
        verbose_eval : bool or int
            Verbosidad del entrenamiento
            
        Returns:
        --------
        CatBoostRegressor : Modelo entrenado
        """
        if hyperparameters is None:
            hyperparameters = {
                'iterations': 1000,
                'loss_function': 'RMSE',
                'eval_metric': 'RMSE',
                'random_seed': 42,
                'verbose': False,
                'allow_writing_files': False
            }
        else:
            hyperparameters = hyperparameters.copy()
            if 'random_seed' not in hyperparameters:
                hyperparameters['random_seed'] = 42
            if 'verbose' not in hyperparameters:
                hyperparameters['verbose'] = False
            if 'allow_writing_files' not in hyperparameters:
                hyperparameters['allow_writing_files'] = False
        
        self.model = CatBoostRegressor(**hyperparameters)
        
        # Crear pools
        train_pool = Pool(X_train, y_train, cat_features=self.categorical_features_indices)
        
        # Configurar fit_params
        fit_params = {'verbose': verbose_eval}
        
        # Si hay datos de validación, configurar early stopping
        if X_val is not None and y_val is not None:
            val_pool = Pool(X_val, y_val, cat_features=self.categorical_features_indices)
            fit_params['eval_set'] = val_pool
            fit_params['early_stopping_rounds'] = early_stopping_rounds
            fit_params['use_best_model'] = True
        
        # Entrenar el modelo
        self.model.fit(train_pool, **fit_params)
        
        self.feature_names = X_train.columns.tolist()
        self.target_name = y_train.name if y_train.name else 'target'
        self.is_trained = True
        
        # Guardar historial de entrenamiento si está disponible
        if hasattr(self.model, 'evals_result_'):
            self.training_history = self.model.evals_result_
        
        # Calcular importancia de características
        self.feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return self.model
    
    def calculate_r2_score(self, X_test, y_test):
        """
        Calcula el coeficiente de determinación R².
        
        Parameters:
        -----------
        X_test : pd.DataFrame
            Características de prueba
        y_test : pd.Series
            Variable objetivo de prueba
            
        Returns:
        --------
        float : Valor de R²
        """
        if not self.is_trained:
            raise ValueError("El modelo no ha sido entrenado")
            
        test_pool = Pool(X_test, cat_features=self.categorical_features_indices)
        y_pred = self.model.predict(test_pool)
        return r2_score(y_test, y_pred)
    
    def calculate_mse(self, X_test, y_test):
        """
        Calcula el Error Cuadrático Medio (MSE).
        
        Parameters:
        -----------
        X_test : pd.DataFrame
            Características de prueba
        y_test : pd.Series
            Variable objetivo de prueba
            
        Returns:
        --------
        float : Valor de MSE
        """
        if not self.is_trained:
            raise ValueError("El modelo no ha sido entrenado")
            
        test_pool = Pool(X_test, cat_features=self.categorical_features_indices)
        y_pred = self.model.predict(test_pool)
        return mean_squared_error(y_test, y_pred)
    
    def calculate_rmse(self, X_test, y_test):
        """
        Calcula la Raíz del Error Cuadrático Medio (RMSE).
        
        Parameters:
        -----------
        X_test : pd.DataFrame
            Características de prueba
        y_test : pd.Series
            Variable objetivo de prueba
            
        Returns:
        --------
        float : Valor de RMSE
        """
        mse = self.calculate_mse(X_test, y_test)
        return np.sqrt(mse)
    
    def calculate_mae(self, X_test, y_test):
        """
        Calcula el Error Absoluto Medio (MAE).
        
        Parameters:
        -----------
        X_test : pd.DataFrame
            Características de prueba
        y_test : pd.Series
            Variable objetivo de prueba
            
        Returns:
        --------
        float : Valor de MAE
        """
        if not self.is_trained:
            raise ValueError("El modelo no ha sido entrenado")
            
        test_pool = Pool(X_test, cat_features=self.categorical_features_indices)
        y_pred = self.model.predict(test_pool)
        return mean_absolute_error(y_test, y_pred)
    
    def get_feature_importance(self, top_n=None, importance_type='FeatureImportance'):
        """
        Obtiene la importancia de las características.
        
        Parameters:
        -----------
        top_n : int, optional
            Número de características más importantes a devolver
        importance_type : str
            Tipo de importancia ('FeatureImportance', 'ShapValues', 'PredictionValuesChange')
            
        Returns:
        --------
        pd.DataFrame : DataFrame con características e importancia
        """
        if not self.is_trained:
            raise ValueError("El modelo no ha sido entrenado")
        
        if importance_type == 'FeatureImportance':
            importance_df = self.feature_importance
        elif importance_type == 'ShapValues':
            try:
                shap_values = self.model.get_feature_importance(type='ShapValues')
                importance_df = pd.DataFrame({
                    'feature': self.feature_names,
                    'importance': np.abs(shap_values).mean(axis=0)
                }).sort_values('importance', ascending=False)
            except:
                print("   ⚠️ SHAP values no disponibles, usando FeatureImportance")
                importance_df = self.feature_importance
        elif importance_type == 'PredictionValuesChange':
            try:
                pvc_values = self.model.get_feature_importance(type='PredictionValuesChange')
                importance_df = pd.DataFrame({
                    'feature': self.feature_names,
                    'importance': pvc_values
                }).sort_values('importance', ascending=False)
            except:
                print("   ⚠️ PredictionValuesChange no disponible, usando FeatureImportance")
                importance_df = self.feature_importance
        else:
            importance_df = self.feature_importance
            
        if top_n is not None:
            return importance_df.head(top_n)
        return importance_df
    
    def predict(self, X):
        """
        Realiza predicciones con el modelo entrenado.
        
        Parameters:
        -----------
        X : pd.DataFrame
            Características para predicción
            
        Returns:
        --------
        np.array : Predicciones
        """
        if not self.is_trained:
            raise ValueError("El modelo no ha sido entrenado")
        
        test_pool = Pool(X, cat_features=self.categorical_features_indices)
        return self.model.predict(test_pool)
    
    def predict_with_uncertainty(self, X, prediction_type='RMSEWithUncertainty'):
        """
        Realiza predicciones con estimación de incertidumbre (si está disponible).
        
        Parameters:
        -----------
        X : pd.DataFrame
            Características para predicción
        prediction_type : str
            Tipo de predicción con incertidumbre
            
        Returns:
        --------
        tuple : (predicciones, incertidumbres) o solo predicciones si no está disponible
        """
        if not self.is_trained:
            raise ValueError("El modelo no ha sido entrenado")
        
        test_pool = Pool(X, cat_features=self.categorical_features_indices)
        
        try:
            # Intentar obtener predicciones con incertidumbre
            predictions = self.model.predict(test_pool, prediction_type=prediction_type)
            if prediction_type == 'RMSEWithUncertainty':
                return predictions['prediction'], predictions['uncertainty']
            else:
                return predictions, None
        except:
            # Si no está disponible, retornar predicciones normales
            predictions = self.model.predict(test_pool)
            return predictions, None
    
    def _prepare_save_path(self, save_path, file_extension):
        """
        Prepara la ruta de guardado creando directorios y agregando extensión si es necesario.
        
        Parameters:
        -----------
        save_path : str
            Ruta base para guardar
        file_extension : str
            Extensión del archivo
            
        Returns:
        --------
        str : Ruta completa preparada
        """
        if save_path is None:
            return None
            
        save_path = Path(save_path)
        
        # Agregar extensión si no la tiene
        if save_path.suffix == '':
            save_path = save_path.with_suffix(file_extension)
        
        # Crear directorio padre si no existe
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        return str(save_path)
    
    def plot_feature_importance_matplotlib(self, top_n=15, importance_type='FeatureImportance', save_path=None):
        """
        Visualiza la importancia de características usando matplotlib.
        
        Parameters:
        -----------
        top_n : int
            Número de características más importantes a mostrar
        importance_type : str
            Tipo de importancia
        save_path : str, optional
            Ruta para guardar la imagen
        """
        if not self.is_trained:
            raise ValueError("El modelo no ha sido entrenado")
        
        importance_data = self.get_feature_importance(top_n, importance_type)
        
        plt.figure(figsize=(12, 8))
        bars = plt.barh(range(len(importance_data)), importance_data['importance'])
        plt.yticks(range(len(importance_data)), importance_data['feature'])
        plt.xlabel(f'Importancia ({importance_type})')
        plt.ylabel('Características')
        plt.title(f'Top {len(importance_data)} Características más Importantes - CatBoost ({importance_type})')
        plt.gca().invert_yaxis()
        
        # Agregar valores en las barras
        for i, bar in enumerate(bars):
            width = bar.get_width()
            plt.text(width, bar.get_y() + bar.get_height()/2, 
                    f'{width:.3f}', ha='left', va='center')
        
        plt.tight_layout()
        
        if save_path:
            prepared_path = self._prepare_save_path(save_path, '.png')
            plt.savefig(prepared_path, dpi=300, bbox_inches='tight')
            print(f"   💾 Gráfico de importancia guardado en: {prepared_path}")
        
        plt.show()
    
    def plot_feature_importance_plotly(self, top_n=15, importance_type='FeatureImportance', save_path=None):
        """
        Visualiza la importancia de características usando plotly.
        
        Parameters:
        -----------
        top_n : int
            Número de características más importantes a mostrar
        importance_type : str
            Tipo de importancia
        save_path : str, optional
            Ruta para guardar la imagen
        """
        if not self.is_trained:
            raise ValueError("El modelo no ha sido entrenado")
        
        importance_data = self.get_feature_importance(top_n, importance_type)
        
        fig = go.Figure(go.Bar(
            x=importance_data['importance'],
            y=importance_data['feature'],
            orientation='h',
            text=importance_data['importance'].round(3),
            textposition='outside'
        ))
        
        fig.update_layout(
            title=f'Top {len(importance_data)} Características más Importantes - CatBoost ({importance_type})',
            xaxis_title=f'Importancia ({importance_type})',
            yaxis_title='Características',
            height=max(400, len(importance_data) * 25),
            yaxis={'categoryorder': 'total ascending'}
        )
        
        if save_path:
            prepared_path = self._prepare_save_path(save_path, '.html')
            try:
                fig.write_html(prepared_path)
                print(f"   💾 Gráfico interactivo de importancia guardado en: {prepared_path}")
            except Exception as e:
                print(f"   ⚠️ Error al guardar archivo: {e}")
        
        fig.show()
    
    def plot_training_history_matplotlib(self, save_path=None):
        """
        Visualiza el historial de entrenamiento usando matplotlib.
        
        Parameters:
        -----------
        save_path : str, optional
            Ruta para guardar la imagen
        """
        if not self.is_trained or self.training_history is None:
            print("   ⚠️ No hay historial de entrenamiento disponible")
            return
        
        plt.figure(figsize=(10, 6))
        
        for dataset_name, metrics in self.training_history.items():
            for metric_name, values in metrics.items():
                plt.plot(values, label=f'{dataset_name}_{metric_name}')
        
        plt.xlabel('Iteraciones')
        plt.ylabel('Métrica')
        plt.title('Historial de Entrenamiento - CatBoost')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            prepared_path = self._prepare_save_path(save_path, '.png')
            plt.savefig(prepared_path, dpi=300, bbox_inches='tight')
            print(f"   💾 Historial de entrenamiento guardado en: {prepared_path}")
        
        plt.show()
    
    def plot_training_history_plotly(self, save_path=None):
        """
        Visualiza el historial de entrenamiento usando plotly.
        
        Parameters:
        -----------
        save_path : str, optional
            Ruta para guardar la imagen
        """
        if not self.is_trained or self.training_history is None:
            print("   ⚠️ No hay historial de entrenamiento disponible")
            return
        
        fig = go.Figure()
        
        for dataset_name, metrics in self.training_history.items():
            for metric_name, values in metrics.items():
                fig.add_trace(go.Scatter(
                    y=values,
                    mode='lines',
                    name=f'{dataset_name}_{metric_name}'
                ))
        
        fig.update_layout(
            title='Historial de Entrenamiento - CatBoost',
            xaxis_title='Iteraciones',
            yaxis_title='Métrica',
            height=500
        )
        
        if save_path:
            prepared_path = self._prepare_save_path(save_path, '.html')
            try:
                fig.write_html(prepared_path)
                print(f"   💾 Historial de entrenamiento interactivo guardado en: {prepared_path}")
            except Exception as e:
                print(f"   ⚠️ Error al guardar archivo: {e}")
        
        fig.show()
    
    def plot_results_matplotlib(self, X_test, y_test, save_path=None):
        """
        Visualiza los resultados usando matplotlib.
        
        Parameters:
        -----------
        X_test : pd.DataFrame
            Características de prueba
        y_test : pd.Series
            Variable objetivo de prueba
        save_path : str, optional
            Ruta para guardar la imagen
        """
        if not self.is_trained:
            raise ValueError("El modelo no ha sido entrenado")
            
        test_pool = Pool(X_test, cat_features=self.categorical_features_indices)
        y_pred = self.model.predict(test_pool)
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Gráfico 1: Predicciones vs Valores reales
        ax1.scatter(y_test, y_pred, alpha=0.7)
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        ax1.set_xlabel('Valores Reales')
        ax1.set_ylabel('Predicciones')
        ax1.set_title('Predicciones vs Valores Reales')
        ax1.grid(True, alpha=0.3)
        
        # Gráfico 2: Residuales
        residuals = y_test - y_pred
        ax2.scatter(y_pred, residuals, alpha=0.7)
        ax2.axhline(y=0, color='r', linestyle='--')
        ax2.set_xlabel('Predicciones')
        ax2.set_ylabel('Residuales')
        ax2.set_title('Gráfico de Residuales')
        ax2.grid(True, alpha=0.3)
        
        # Gráfico 3: Distribución de residuales
        ax3.hist(residuals, bins=30, alpha=0.7, edgecolor='black')
        ax3.set_xlabel('Residuales')
        ax3.set_ylabel('Frecuencia')
        ax3.set_title('Distribución de Residuales')
        ax3.grid(True, alpha=0.3)
        
        # Gráfico 4: Historial de entrenamiento o Q-Q plot
        if self.training_history:
            for dataset_name, metrics in self.training_history.items():
                for metric_name, values in metrics.items():
                    ax4.plot(values, label=f'{dataset_name}_{metric_name}')
            ax4.set_xlabel('Iteraciones')
            ax4.set_ylabel('Métrica')
            ax4.set_title('Historial de Entrenamiento')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        else:
            # Si no hay historial, mostrar Q-Q plot
            from scipy import stats
            stats.probplot(residuals, dist="norm", plot=ax4)
            ax4.set_title('Q-Q Plot de Residuales')
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            prepared_path = self._prepare_save_path(save_path, '.png')
            plt.savefig(prepared_path, dpi=300, bbox_inches='tight')
            print(f"   💾 Gráfico de resultados guardado en: {prepared_path}")
        
        plt.show()
    
    def plot_results_plotly(self, X_test, y_test, save_path=None):
        """
        Visualiza los resultados usando plotly.
        
        Parameters:
        -----------
        X_test : pd.DataFrame
            Características de prueba
        y_test : pd.Series
            Variable objetivo de prueba
        save_path : str, optional
            Ruta para guardar la imagen
        """
        if not self.is_trained:
            raise ValueError("El modelo no ha sido entrenado")
            
        test_pool = Pool(X_test, cat_features=self.categorical_features_indices)
        y_pred = self.model.predict(test_pool)
        residuals = y_test - y_pred
        
        # Crear subplots
        subplot_titles = [
            'Predicciones vs Valores Reales',
            'Gráfico de Residuales',
            'Distribución de Residuales',
            'Historial de Entrenamiento' if self.training_history else 'Q-Q Plot de Residuales'
        ]
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=subplot_titles,
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Gráfico 1: Predicciones vs Valores reales
        fig.add_trace(
            go.Scatter(x=y_test, y=y_pred, mode='markers', name='Predicciones',
                      marker=dict(opacity=0.7)),
            row=1, col=1
        )
        
        # Línea diagonal perfecta
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        fig.add_trace(
            go.Scatter(x=[min_val, max_val], y=[min_val, max_val],
                      mode='lines', name='Línea perfecta',
                      line=dict(color='red', dash='dash')),
            row=1, col=1
        )
        
        # Gráfico 2: Residuales
        fig.add_trace(
            go.Scatter(x=y_pred, y=residuals, mode='markers', name='Residuales',
                      marker=dict(opacity=0.7)),
            row=1, col=2
        )
        
        # Línea horizontal en 0
        fig.add_trace(
            go.Scatter(x=[y_pred.min(), y_pred.max()], y=[0, 0],
                      mode='lines', name='Línea cero',
                      line=dict(color='red', dash='dash')),
            row=1, col=2
        )
        
        # Gráfico 3: Distribución de residuales
        fig.add_trace(
            go.Histogram(x=residuals, name='Distribución residuales',
                        nbinsx=30, opacity=0.7),
            row=2, col=1
        )
        
        # Gráfico 4: Historial de entrenamiento o Q-Q plot
        if self.training_history:
            for dataset_name, metrics in self.training_history.items():
                for metric_name, values in metrics.items():
                    fig.add_trace(
                        go.Scatter(y=values, mode='lines',
                                  name=f'{dataset_name}_{metric_name}'),
                        row=2, col=2
                    )
        else:
            # Q-Q plot aproximado
            from scipy import stats
            theoretical_quantiles = np.sort(stats.norm.rvs(size=len(residuals), random_state=42))
            sample_quantiles = np.sort(residuals)
            fig.add_trace(
                go.Scatter(x=theoretical_quantiles, y=sample_quantiles,
                          mode='markers', name='Q-Q Plot'),
                row=2, col=2
            )
            # Línea de referencia
            fig.add_trace(
                go.Scatter(x=[theoretical_quantiles.min(), theoretical_quantiles.max()],
                          y=[sample_quantiles.min(), sample_quantiles.max()],
                          mode='lines', name='Línea de referencia',
                          line=dict(color='red', dash='dash')),
                row=2, col=2
            )
        
        # Actualizar layout
        fig.update_layout(
            height=800,
            showlegend=True,
            title_text="Análisis Completo de CatBoost"
        )
        
        # Actualizar ejes
        fig.update_xaxes(title_text="Valores Reales", row=1, col=1)
        fig.update_yaxes(title_text="Predicciones", row=1, col=1)
        fig.update_xaxes(title_text="Predicciones", row=1, col=2)
        fig.update_yaxes(title_text="Residuales", row=1, col=2)
        fig.update_xaxes(title_text="Residuales", row=2, col=1)
        fig.update_yaxes(title_text="Frecuencia", row=2, col=1)
        
        if self.training_history:
            fig.update_xaxes(title_text="Iteraciones", row=2, col=2)
            fig.update_yaxes(title_text="Métrica", row=2, col=2)
        else:
            fig.update_xaxes(title_text="Cuantiles Teóricos", row=2, col=2)
            fig.update_yaxes(title_text="Cuantiles de Muestra", row=2, col=2)
        
        if save_path:
            prepared_path = self._prepare_save_path(save_path, '.html')
            try:
                fig.write_html(prepared_path)
                print(f"   💾 Gráfico interactivo de resultados guardado en: {prepared_path}")
            except Exception as e:
                print(f"   ⚠️ Error al guardar archivo: {e}")
        
        fig.show()
    
    def generate_report(self, X_test, y_test):
        """
        Genera un reporte completo del análisis de CatBoost.
        
        Parameters:
        -----------
        X_test : pd.DataFrame
            Características de prueba
        y_test : pd.Series
            Variable objetivo de prueba
            
        Returns:
        --------
        dict : Diccionario con todos los resultados
        """
        if not self.is_trained:
            raise ValueError("El modelo no ha sido entrenado")
            
        # Calcular métricas
        r2 = self.calculate_r2_score(X_test, y_test)
        mse = self.calculate_mse(X_test, y_test)
        rmse = self.calculate_rmse(X_test, y_test)
        mae = self.calculate_mae(X_test, y_test)
        
        # Obtener predicciones
        test_pool = Pool(X_test, cat_features=self.categorical_features_indices)
        y_pred = self.model.predict(test_pool)
        
        report = {
            'model_info': {
                'type': 'CatBoost Regressor',
                'iterations': self.model.get_param('iterations'),
                'depth': self.model.get_param('depth'),
                'learning_rate': self.model.get_param('learning_rate'),
                'l2_leaf_reg': self.model.get_param('l2_leaf_reg'),
                'bagging_temperature': self.model.get_param('bagging_temperature'),
                'random_strength': self.model.get_param('random_strength'),
                'n_features': len(self.feature_names),
                'feature_names': self.feature_names,
                'target_name': self.target_name,
                'categorical_features': self.categorical_features,
                'categorical_features_indices': self.categorical_features_indices
            },
            'optimization_info': self.optimization_history,
            'best_hyperparameters': self.best_params,
            'metrics': {
                'r2_score': r2,
                'mse': mse,
                'rmse': rmse,
                'mae': mae
            },
            'feature_importance': self.feature_importance.to_dict('records'),
            'training_history': self.training_history,
            'sample_predictions': {
                'actual': y_test.head().tolist(),
                'predicted': y_pred[:5].tolist()
            }
        }
        
        return report
    
    def save_model_info(self, save_path):
        """
        Guarda información completa del modelo en formato JSON.
        
        Parameters:
        -----------
        save_path : str
            Ruta donde guardar la información del modelo
        """
        if not self.is_trained:
            raise ValueError("El modelo no ha sido entrenado")
        
        prepared_path = self._prepare_save_path(save_path, '.json')
        
        model_info = {
            'timestamp': datetime.now().isoformat(),
            'model_type': 'CatBoostRegressor',
            'hyperparameters': {
                'iterations': self.model.get_param('iterations'),
                'depth': self.model.get_param('depth'),
                'learning_rate': self.model.get_param('learning_rate'),
                'l2_leaf_reg': self.model.get_param('l2_leaf_reg'),
                'bagging_temperature': self.model.get_param('bagging_temperature'),
                'random_strength': self.model.get_param('random_strength'),
                'loss_function': self.model.get_param('loss_function'),
                'eval_metric': self.model.get_param('eval_metric'),
                'random_seed': self.model.get_param('random_seed')
            },
            'optimization_history': self.optimization_history,
            'feature_names': self.feature_names,
            'target_name': self.target_name,
            'categorical_features': self.categorical_features,
            'categorical_features_indices': self.categorical_features_indices,
            'feature_importance': self.feature_importance.to_dict('records'),
            'training_history': self.training_history
        }
        
        with open(prepared_path, 'w', encoding='utf-8') as f:
            json.dump(model_info, f, indent=2, ensure_ascii=False)
        
        print(f"   💾 Información del modelo guardada en: {prepared_path}")
    
    def complete_analysis(self, X_train, X_test, y_train, y_test,
                         optimization_method='auto', manual_params=None,
                         cv_folds=5, speed_mode='balanced',
                         early_stopping_rounds=100, validation_split=0.1,
                         visualization='matplotlib', save_plots=None,
                         save_model_info_path=None, show_report=True):
        """
        Función principal que ejecuta el análisis completo de CatBoost.
        
        Parameters:
        -----------
        X_train, X_test : pd.DataFrame
            Características de entrenamiento y prueba
        y_train, y_test : pd.Series
            Variable objetivo de entrenamiento y prueba
        optimization_method : str
            Método de optimización ('auto', 'grid', 'random', 'optuna', 'manual')
        manual_params : dict, optional
            Hiperparámetros manuales (solo si optimization_method='manual')
        cv_folds : int
            Número de folds para validación cruzada (3, 5, 10)
        speed_mode : str
            Velocidad de optimización ('fast', 'balanced', 'exhaustive')
        early_stopping_rounds : int
            Número de rondas para early stopping
        validation_split : float
            Fracción de datos de entrenamiento para validación
        visualization : str
            Tipo de visualización ('matplotlib' o 'plotly')
        save_plots : str, optional
            Ruta base para guardar visualizaciones
        save_model_info_path : str, optional
            Ruta para guardar información del modelo
        show_report : bool
            Mostrar reporte detallado
            
        Returns:
        --------
        dict : Reporte completo del análisis
        """
        print("🐱 Iniciando análisis completo de CatBoost...")
        print("=" * 60)
        
        # 1. Validar inputs
        print("1. Validando datos de entrada...")
        self.validate_inputs(X_train, X_test, y_train, y_test)
        print("   ✅ Validación exitosa")
        
        # 2. Detectar características categóricas
        print("2. Detectando características categóricas...")
        self.categorical_features, self.categorical_features_indices = self.detect_categorical_features(X_train)
        if self.categorical_features:
            print(f"   📊 Características categóricas detectadas: {self.categorical_features}")
            print(f"   📊 Índices: {self.categorical_features_indices}")
        else:
            print("   📊 No se detectaron características categóricas")
        
        # 3. Optimización de hiperparámetros
        print("3. Optimización de hiperparámetros...")
        
        if optimization_method == 'manual':
            if manual_params is None:
                print("   ⚠️ No se proporcionaron parámetros manuales. Usando valores por defecto.")
                self.best_params = {
                    'iterations': 1000,
                    'loss_function': 'RMSE',
                    'eval_metric': 'RMSE',
                    'random_seed': 42,
                    'verbose': False,
                    'allow_writing_files': False
                }
            else:
                self.best_params = manual_params
            print(f"   🔧 Usando hiperparámetros manuales: {self.best_params}")
            
        elif optimization_method == 'grid':
            self.optimize_hyperparameters_grid(X_train, y_train, cv_folds, speed_mode)
            
        elif optimization_method == 'random':
            n_iter = {'fast': 50, 'balanced': 100, 'exhaustive': 200}[speed_mode]
            self.optimize_hyperparameters_random(X_train, y_train, cv_folds, speed_mode, n_iter=n_iter)
            
        elif optimization_method == 'optuna':
            if not OPTUNA_AVAILABLE:
                print("   ⚠️ Optuna no disponible. Cambiando a RandomizedSearchCV...")
                n_iter = {'fast': 50, 'balanced': 100, 'exhaustive': 200}[speed_mode]
                self.optimize_hyperparameters_random(X_train, y_train, cv_folds, speed_mode, n_iter=n_iter)
            else:
                n_trials = {'fast': 50, 'balanced': 100, 'exhaustive': 200}[speed_mode]
                self.optimize_hyperparameters_optuna(X_train, y_train, cv_folds, speed_mode, n_trials=n_trials)
                
        elif optimization_method == 'auto':
            # Selección automática basada en el tamaño del dataset
            n_samples = X_train.shape[0]
            n_features = X_train.shape[1]
            
            if n_samples < 1000 and n_features < 10:
                print("   🤖 Auto-selección: Dataset pequeño → GridSearchCV")
                self.optimize_hyperparameters_grid(X_train, y_train, cv_folds, speed_mode)
            elif OPTUNA_AVAILABLE:
                print("   🤖 Auto-selección: Dataset mediano/grande → Optuna")
                n_trials = {'fast': 50, 'balanced': 100, 'exhaustive': 200}[speed_mode]
                self.optimize_hyperparameters_optuna(X_train, y_train, cv_folds, speed_mode, n_trials=n_trials)
            else:
                print("   🤖 Auto-selección: Optuna no disponible → RandomizedSearchCV")
                n_iter = {'fast': 50, 'balanced': 100, 'exhaustive': 200}[speed_mode]
                self.optimize_hyperparameters_random(X_train, y_train, cv_folds, speed_mode, n_iter=n_iter)
        else:
            raise ValueError("optimization_method debe ser 'auto', 'grid', 'random', 'optuna' o 'manual'")
        
        # 4. Preparar datos de validación para early stopping
        print("4. Preparando datos de validación...")
        if validation_split > 0 and early_stopping_rounds > 0:
            from sklearn.model_selection import train_test_split
            X_train_final, X_val, y_train_final, y_val = train_test_split(
                X_train, y_train, test_size=validation_split, random_state=42
            )
            print(f"   📊 Usando {validation_split*100:.1f}% de datos para validación y early stopping")
        else:
            X_train_final, X_val, y_train_final, y_val = X_train, None, y_train, None
            print("   📊 Entrenando sin early stopping")
        
        # 5. Entrenar modelo final
        print("5. Entrenando modelo final...")
        self.train_model(X_train_final, y_train_final, X_val, y_val, self.best_params, early_stopping_rounds)
        print("   🎯 Modelo entrenado exitosamente")
        
        # 6. Generar reporte
        print("6. Generando métricas y reporte...")
        report = self.generate_report(X_test, y_test)
        
        if show_report:
            self._print_detailed_report(report)
        
        # 7. Generar visualizaciones
        print("7. Generando visualizaciones...")
        
        # Visualización de resultados
        results_path = None
        importance_path = None
        history_path = None
        
        if save_plots:
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            results_path = f"{save_plots}_results_{timestamp}"
            importance_path = f"{save_plots}_importance_{timestamp}"
            history_path = f"{save_plots}_history_{timestamp}"
        
        if visualization.lower() == 'matplotlib':
            self.plot_results_matplotlib(X_test, y_test, results_path)
            self.plot_feature_importance_matplotlib(save_path=importance_path)
            if self.training_history:
                self.plot_training_history_matplotlib(history_path)
        elif visualization.lower() == 'plotly':
            self.plot_results_plotly(X_test, y_test, results_path)
            self.plot_feature_importance_plotly(save_path=importance_path)
            if self.training_history:
                self.plot_training_history_plotly(history_path)
        else:
            print("   ⚠️ Tipo de visualización no reconocido. Usando matplotlib por defecto.")
            self.plot_results_matplotlib(X_test, y_test, results_path)
            self.plot_feature_importance_matplotlib(save_path=importance_path)
            if self.training_history:
                self.plot_training_history_matplotlib(history_path)
        
        # 8. Guardar información del modelo
        if save_model_info_path:
            print("8. Guardando información del modelo...")
            self.save_model_info(save_model_info_path)
        
        print("\n✅ Análisis completo de CatBoost finalizado!")
        print("=" * 60)
        
        return report
    
    def _print_detailed_report(self, report):
        """
        Imprime un reporte detallado formateado.
        
        Parameters:
        -----------
        report : dict
            Reporte generado por generate_report()
        """
        print("\n📋 REPORTE DETALLADO DE CATBOOST")
        print("=" * 60)
        
        # Información del modelo
        model_info = report['model_info']
        print(f"🐱 Configuración del modelo:")
        print(f"   Número de iteraciones: {model_info['iterations']}")
        print(f"   Profundidad: {model_info['depth']}")
        print(f"   Tasa de aprendizaje: {model_info['learning_rate']}")
        print(f"   L2 leaf regularization: {model_info['l2_leaf_reg']}")
        print(f"   Bagging temperature: {model_info['bagging_temperature']}")
        print(f"   Random strength: {model_info['random_strength']}")
        print(f"   Total características: {model_info['n_features']}")
        print(f"   Variable objetivo: {model_info['target_name']}")
        if model_info['categorical_features']:
            print(f"   Características categóricas: {model_info['categorical_features']}")
        
        # Información de optimización
        if report['optimization_info']:
            opt_info = report['optimization_info']
            print(f"\n🔍 Optimización de hiperparámetros:")
            print(f"   Método usado: {opt_info['method']}")
            print(f"   Tiempo de optimización: {opt_info['time_seconds']:.2f} segundos")
            print(f"   Mejor score de validación: {opt_info['best_score']:.4f}")
            if 'total_combinations' in opt_info:
                print(f"   Combinaciones evaluadas: {opt_info['total_combinations']}")
            elif 'total_iterations' in opt_info:
                print(f"   Iteraciones evaluadas: {opt_info['total_iterations']}")
            elif 'total_trials' in opt_info:
                print(f"   Trials evaluados: {opt_info['total_trials']}")
        
        # Mejores hiperparámetros
        if report['best_hyperparameters']:
            print(f"\n🎯 Mejores hiperparámetros encontrados:")
            for param, value in report['best_hyperparameters'].items():
                if param not in ['loss_function', 'eval_metric', 'random_seed', 'verbose', 'allow_writing_files']:
                    print(f"   {param}: {value}")
        
        # Métricas de evaluación
        metrics = report['metrics']
        print(f"\n📊 Métricas de evaluación:")
        print(f"   R² Score: {metrics['r2_score']:.4f}")
        print(f"   MSE: {metrics['mse']:.4f}")
        print(f"   RMSE: {metrics['rmse']:.4f}")
        print(f"   MAE: {metrics['mae']:.4f}")
        
        # Top características importantes
        print(f"\n🏆 Top 10 características más importantes:")
        for i, feature_info in enumerate(report['feature_importance'][:10]):
            print(f"   {i+1:2d}. {feature_info['feature']:<25} {feature_info['importance']:.3f}")
        
        # Información de entrenamiento
        if report['training_history']:
            print(f"\n📈 Información de entrenamiento:")
            print(f"   Early stopping activado: Sí")
            for dataset_name, metrics in report['training_history'].items():
                for metric_name, values in metrics.items():
                    print(f"   {dataset_name}_{metric_name} final: {values[-1]:.4f}")
        else:
            print(f"\n📈 Información de entrenamiento:")
            print(f"   Early stopping activado: No")


# Función de conveniencia para uso rápido
def quick_catboost(X_train, X_test, y_train, y_test,
                   optimization_method='auto', speed_mode='balanced',
                   visualization='matplotlib', save_plots=None):
    """
    Función de conveniencia para ejecutar análisis de CatBoost rápidamente.
    
    Parameters:
    -----------
    X_train, X_test : pd.DataFrame
        Características de entrenamiento y prueba
    y_train, y_test : pd.Series
        Variable objetivo de entrenamiento y prueba
    optimization_method : str
        Método de optimización ('auto', 'grid', 'random', 'optuna', 'manual')
    speed_mode : str
        Velocidad de optimización ('fast', 'balanced', 'exhaustive')
    visualization : str
        Tipo de visualización ('matplotlib' o 'plotly')
    save_plots : str, optional
        Ruta base para guardar visualizaciones
        
    Returns:
    --------
    tuple : (CatBoostSystem, dict)
        Sistema entrenado y reporte completo
    """
    system = CatBoostSystem()
    report = system.complete_analysis(
        X_train, X_test, y_train, y_test,
        optimization_method=optimization_method,
        speed_mode=speed_mode,
        visualization=visualization,
        save_plots=save_plots
    )
    
    return system, report


# Ejemplo de uso
if __name__ == "__main__":
    # Crear datos de ejemplo
    np.random.seed(42)
    n_samples = 1000
    
    print("🐱 EJEMPLO DE CATBOOST REGRESSOR")
    print("=" * 50)
    
    # Crear dataset con características numéricas y categóricas
    X = pd.DataFrame({
        'numeric_1': np.random.normal(100, 20, n_samples),
        'numeric_2': np.random.normal(50, 10, n_samples),
        'categorical_1': np.random.choice(['Low', 'Medium', 'High'], n_samples),
        'categorical_2': np.random.randint(1, 5, n_samples),
        'numeric_3': np.random.exponential(2, n_samples),
        'categorical_3': np.random.choice(['Type_A', 'Type_B', 'Type_C', 'Type_D'], n_samples)
    })
    
    # Convertir categóricas apropiadamente
    X['categorical_1'] = X['categorical_1'].astype('category')
    X['categorical_3'] = X['categorical_3'].astype('category')
    
    y = pd.Series(
        2.5 * X['numeric_1'] + 
        1.5 * X['numeric_2'] + 
        0.5 * X['numeric_3'] +
        X['categorical_2'] * 1000 +
        (X['categorical_1'].cat.codes * 800) +
        (X['categorical_3'].cat.codes * 300) +
        np.random.normal(0, 100, n_samples),
        name='target_variable'
    )
    
    # División train/test
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Ejecutar análisis rápido
    system, report = quick_catboost(
        X_train, X_test, y_train, y_test,
        optimization_method='auto',
        speed_mode='fast',
        visualization='matplotlib'
    )
    
    print("\n" + "="*70)
    print("✅ Análisis de ejemplo completado exitosamente!")
    print("="*70)


"""
EJEMPLOS DE USO:

# Uso rápido con configuración automática
system, report = quick_catboost(
    X_train, X_test, y_train, y_test,
    optimization_method='auto',    # 'auto', 'grid', 'random', 'optuna', 'manual'
    speed_mode='balanced',         # 'fast', 'balanced', 'exhaustive'
    visualization='plotly'         # 'matplotlib' o 'plotly'
)

# Control total
system = CatBoostSystem()
report = system.complete_analysis(
    X_train, X_test, y_train, y_test,
    optimization_method='optuna',
    cv_folds=5,
    speed_mode='balanced',
    early_stopping_rounds=100,
    validation_split=0.15,
    visualization='plotly',
    save_plots='plots/catboost_analysis',
    save_model_info_path='models/catboost_info'
)

# Uso con parámetros manuales
manual_params = {
    'iterations': 800,
    'depth': 8,
    'learning_rate': 0.03,
    'l2_leaf_reg': 5,
    'bagging_temperature': 1,
    'random_strength': 5
}

system = CatBoostSystem()
report = system.complete_analysis(
    X_train, X_test, y_train, y_test,
    optimization_method='manual',
    manual_params=manual_params,
    early_stopping_rounds=50,
    visualization='matplotlib'
)

# Uso de diferentes tipos de importancia
system.plot_feature_importance_plotly(
    top_n=15, 
    importance_type='ShapValues'  # 'FeatureImportance', 'ShapValues', 'PredictionValuesChange'
)

# Características específicas de CatBoost:
# - Manejo automático y robusto de características categóricas
# - Pool objects para manejo eficiente de datos
# - Múltiples tipos de importancia de características (SHAP, etc.)
# - Robustez ante overfitting
# - Soporte nativo para datos con valores faltantes
# - Early stopping automático
"""