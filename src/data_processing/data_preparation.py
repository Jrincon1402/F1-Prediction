"""
Data Preparation Module for F1 Prediction

Este módulo contiene todas las funciones necesarias para preparar los datos
para el entrenamiento de modelos de machine learning.

"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Optional, Dict, Any
import warnings
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')


def analyze_missing_data(df: pd.DataFrame, by_group: Optional[str] = None) -> pd.DataFrame:
    """
    Analiza datos faltantes en el dataframe
    
    Args:
        df: DataFrame a analizar
        by_group: Columna para agrupar el análisis (opcional)
    
    Returns:
        DataFrame con información de datos faltantes
    """
    missing_info = []

    for col in df.columns:
        missing_count = df[col].isnull().sum()
        missing_pct = (missing_count / len(df)) * 100

        missing_info.append({
            'column': col,
            'missing_count': missing_count,
            'missing_percentage': missing_pct,
            'total_rows': len(df)
        })

    missing_df = pd.DataFrame(missing_info)
    missing_df = missing_df[missing_df['missing_count'] > 0].sort_values(
        'missing_percentage', ascending=False
    )

    return missing_df


def impute_by_race(df: pd.DataFrame, columns_to_impute: List[str]) -> Tuple[pd.DataFrame, List[Dict]]:
    """
    Imputa valores faltantes usando el promedio por carrera
    
    Args:
        df: DataFrame con los datos
        columns_to_impute: Lista de columnas a imputar
    
    Returns:
        Tuple con DataFrame imputado y log de imputaciones
    """
    df_imputed = df.copy()
    imputation_summary = []

    for race in df['gp_name'].unique():
        race_mask = df['gp_name'] == race
        race_data = df[race_mask]

        for col in columns_to_impute:
            missing_before = race_data[col].isnull().sum()

            if missing_before > 0:
                # Calcular promedio de la carrera (excluyendo NaN)
                race_mean = race_data[col].mean()

                # Si no hay datos válidos en la carrera, usar promedio global
                if pd.isna(race_mean):
                    race_mean = df[col].mean()

                # Imputar
                df_imputed.loc[race_mask, col] = df_imputed.loc[race_mask, col].fillna(race_mean)

                imputation_summary.append({
                    'race': race,
                    'column': col,
                    'missing_before': missing_before,
                    'imputed_value': race_mean
                })

    return df_imputed, imputation_summary


def merge_features_with_target(features: pd.DataFrame, races: pd.DataFrame) -> pd.DataFrame:
    """
    Realiza el merge entre features y resultados de carrera para crear variable objetivo
    
    Args:
        features: DataFrame con las features
        races: DataFrame con los resultados de carreras
    
    Returns:
        DataFrame con features y variable objetivo
    """
    # Preparar datos de resultados
    race_results = races[["FullName", "gp_name", "Position"]].copy()
    race_results.rename(columns={'Position': 'final_position'}, inplace=True)
    
    # Crear claves de merge
    features['merge_key'] = features['driver_name'] + '_' + features['gp_name']
    race_results['merge_key'] = race_results['FullName'] + '_' + race_results['gp_name']
    
    # Hacer el merge
    df_merged = features.merge(
        race_results[['merge_key', 'final_position']],
        on='merge_key',
        how='left'
    )
    
    # Completar posiciones faltantes automáticamente
    missing_matches = df_merged['final_position'].isna().sum()
    
    if missing_matches > 0:
        for idx, row in df_merged[df_merged['final_position'].isna()].iterrows():
            gp_name = row['gp_name']
            
            # Obtener todas las posiciones ocupadas en esa carrera
            gp_positions = df_merged[
                (df_merged['gp_name'] == gp_name) &
                (df_merged['final_position'].notna())
            ]['final_position'].tolist()
            
            # Encontrar la posición faltante (1-20)
            all_positions = set(range(1, 21))
            occupied_positions = set(gp_positions)
            missing_positions = list(all_positions - occupied_positions)
            
            if missing_positions:
                missing_position = missing_positions[0]
                df_merged.loc[idx, 'final_position'] = missing_position
    
    return df_merged


def select_features(df: pd.DataFrame) -> List[str]:
    """
    Selecciona las features relevantes para el modelo excluyendo variables no predictivas
    
    Args:
        df: DataFrame con todas las columnas
    
    Returns:
        Lista de nombres de features seleccionadas
    """
    exclude_features = [
        'team_name', 'gp_name', 'driver_name', 'merge_key',  # Variables categóricas/identificadores
        'final_position'  # Variable objetivo
    ]
    
    feature_columns = [col for col in df.columns if col not in exclude_features]
    return feature_columns


def temporal_train_test_split(df: pd.DataFrame, feature_columns: List[str], 
                            test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame, 
                                                           pd.Series, pd.Series]:
    """
    Divide los datos temporalmente por carreras para entrenamiento y prueba
    
    Args:
        df: DataFrame con los datos
        feature_columns: Lista de columnas de features
        test_size: Proporción de carreras para prueba (default: 0.2)
    
    Returns:
        Tuple con X_train, X_test, y_train, y_test
    """
    # División temporal: entrenar con primeras carreras, probar con últimas
    races_ordered = df['gp_name'].unique()
    n_races = len(races_ordered)
    train_races = races_ordered[:int(n_races * (1 - test_size))]
    test_races = races_ordered[int(n_races * (1 - test_size)):]
    
    train_mask = df['gp_name'].isin(train_races)
    test_mask = df['gp_name'].isin(test_races)
    
    X_train = df[train_mask][feature_columns]
    X_test = df[test_mask][feature_columns]
    y_train = df[train_mask]['final_position']
    y_test = df[test_mask]['final_position']
    
    return X_train, X_test, y_train, y_test


def prepare_ml_data(features: pd.DataFrame, races: pd.DataFrame, 
                   test_size: float = 0.2, verbose: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, 
                                                                         pd.Series, pd.Series]:
    """
    Pipeline completo de preparación de datos para machine learning
    
    Args:
        features: DataFrame con las features cargadas
        races: DataFrame con los resultados de carreras
        test_size: Proporción de datos para prueba
        verbose: Si mostrar información del proceso
    
    Returns:
        Tuple con X_train, X_test, y_train, y_test listos para ML
    """
    if verbose:
        print("🔄 Iniciando pipeline de preparación de datos...")
        print(f"📊 Datos iniciales - Features: {features.shape}, Races: {races.shape}")
    
    # 1. Merge con variable objetivo
    if verbose:
        print("🔗 Realizando merge con variable objetivo...")
    
    df_merged = merge_features_with_target(features, races)
    
    if verbose:
        print(f"✅ Merge completado - Shape: {df_merged.shape}")
        print(f"📊 Registros con posición final: {df_merged['final_position'].notna().sum()}")
    
    # 2. Análisis de datos faltantes
    if verbose:
        print("🔍 Analizando datos faltantes...")
    
    missing_analysis = analyze_missing_data(df_merged)
    if len(missing_analysis) > 0 and verbose:
        print(f"⚠️  Se encontraron {len(missing_analysis)} columnas con datos faltantes")
    
    # 3. Imputación de datos faltantes
    if verbose:
        print("🔧 Imputando datos faltantes...")
    
    # Seleccionar columnas numéricas para imputar
    numeric_columns = df_merged.select_dtypes(include=[np.number]).columns.tolist()
    exclude_cols = ['final_position', 'grid_position']
    impute_columns = [col for col in numeric_columns if col not in exclude_cols]
    
    df_clean, imputation_log = impute_by_race(df_merged, impute_columns)
    
    if verbose and imputation_log:
        print(f"✅ Imputación completada - {len(imputation_log)} imputaciones realizadas")
    
    # 4. Selección de features
    if verbose:
        print("🎯 Seleccionando features...")
    
    feature_columns = select_features(df_clean)
    
    if verbose:
        print(f"📋 Features seleccionadas: {len(feature_columns)}")
    
    # 5. Filtrar solo registros válidos
    df_model = df_clean[df_clean['final_position'].notna()].copy()
    
    if verbose:
        print(f"📊 Dataset final - Registros: {len(df_model)}, Carreras: {df_model['gp_name'].nunique()}")
    
    # 6. División temporal train/test
    if verbose:
        print("✂️  Dividiendo datos train/test...")
    
    X_train, X_test, y_train, y_test = temporal_train_test_split(
        df_model, feature_columns, test_size
    )
    
    if verbose:
        print(f"✅ División completada:")
        print(f"   🏋️  Train: {X_train.shape[0]} muestras, {X_train.shape[1]} features")
        print(f"   🧪 Test: {X_test.shape[0]} muestras, {X_test.shape[1]} features")
        print("🎉 Pipeline de preparación completado exitosamente!")
    
    return X_train, X_test, y_train, y_test


def get_feature_info(X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, Any]:
    """
    Obtiene información útil sobre las features para análisis
    
    Args:
        X_train: DataFrame de features de entrenamiento
        y_train: Serie de variable objetivo de entrenamiento
    
    Returns:
        Diccionario con información de features
    """
    # Calcular correlaciones con variable objetivo
    correlations = X_train.corrwith(y_train).sort_values()
    
    # Estadísticas básicas
    feature_stats = X_train.describe()
    
    return {
        'feature_names': list(X_train.columns),
        'n_features': X_train.shape[1],
        'correlations': correlations,
        'feature_stats': feature_stats,
        'top_positive_corr': correlations.tail(5),
        'top_negative_corr': correlations.head(5)
    }