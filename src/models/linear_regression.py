"""
Sistema Modular de Regresión Lineal
Autor: Sistema automatizado para análisis de regresión lineal
Descripción: Sistema completo que detecta automáticamente el tipo de regresión
            y proporciona análisis completo con métricas y visualizaciones
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
import os
from pathlib import Path
warnings.filterwarnings('ignore')


class LinearRegressionSystem:
    """
    Sistema completo de regresión lineal con detección automática del tipo
    y funcionalidades modulares para análisis completo.
    """
    
    def __init__(self):
        self.model = None
        self.regression_type = None
        self.feature_names = None
        self.target_name = None
        self.is_trained = False
        
    def detect_regression_type(self, X_train):
        """
        Detecta automáticamente si es regresión simple o múltiple.
        
        Parameters:
        -----------
        X_train : pd.DataFrame
            Características de entrenamiento
            
        Returns:
        --------
        str : 'simple' o 'multiple'
        """
        if isinstance(X_train, pd.DataFrame):
            n_features = X_train.shape[1]
        else:
            raise ValueError("X_train debe ser un DataFrame de pandas")
            
        if n_features == 1:
            self.regression_type = 'simple'
        else:
            self.regression_type = 'multiple'
            
        return self.regression_type
    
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
            
        # Validar valores nulos
        if X_train.isnull().any().any():
            raise ValueError("X_train contiene valores nulos")
        if X_test.isnull().any().any():
            raise ValueError("X_test contiene valores nulos")
        if y_train.isnull().any():
            raise ValueError("y_train contiene valores nulos")
        if y_test.isnull().any():
            raise ValueError("y_test contiene valores nulos")
            
        return True
    
    def train_model(self, X_train, y_train):
        """
        Entrena el modelo de regresión lineal.
        
        Parameters:
        -----------
        X_train : pd.DataFrame
            Características de entrenamiento
        y_train : pd.Series
            Variable objetivo de entrenamiento
            
        Returns:
        --------
        LinearRegression : Modelo entrenado
        """
        self.model = LinearRegression()
        self.model.fit(X_train, y_train)
        self.feature_names = X_train.columns.tolist()
        self.target_name = y_train.name if y_train.name else 'target'
        self.is_trained = True
        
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
            
        y_pred = self.model.predict(X_test)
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
            
        y_pred = self.model.predict(X_test)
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
            
        y_pred = self.model.predict(X_test)
        return mean_absolute_error(y_test, y_pred)
    
    def get_model_coefficients(self):
        """
        Obtiene los coeficientes del modelo entrenado.
        
        Returns:
        --------
        dict : Diccionario con coeficientes e intercepto
        """
        if not self.is_trained:
            raise ValueError("El modelo no ha sido entrenado")
            
        coefficients = {}
        coefficients['intercept'] = self.model.intercept_
        
        if self.regression_type == 'simple':
            coefficients['coefficient'] = self.model.coef_[0]
            coefficients['feature'] = self.feature_names[0]
        else:
            coefficients['coefficients'] = dict(zip(self.feature_names, self.model.coef_))
            
        return coefficients
    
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
            
        return self.model.predict(X)
    
    def _prepare_save_path(self, save_path, file_extension):
        """
        Prepara la ruta de guardado creando directorios y agregando extensión si es necesario.
        
        Parameters:
        -----------
        save_path : str
            Ruta base para guardar
        file_extension : str
            Extensión del archivo (ej: '.png', '.html')
            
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
            Ruta para guardar la imagen (se agregará .png automáticamente si no tiene extensión)
        """
        if not self.is_trained:
            raise ValueError("El modelo no ha sido entrenado")
            
        y_pred = self.predict(X_test)
        
        if self.regression_type == 'simple':
            # Para regresión simple: scatter plot con línea de regresión
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            # Gráfico 1: Scatter plot con línea de regresión
            ax1.scatter(X_test.iloc[:, 0], y_test, alpha=0.7, label='Datos reales')
            ax1.plot(X_test.iloc[:, 0], y_pred, color='red', linewidth=2, label='Línea de regresión')
            ax1.set_xlabel(self.feature_names[0])
            ax1.set_ylabel(self.target_name)
            ax1.set_title('Regresión Lineal Simple')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
        else:
            # Para regresión múltiple: solo gráfico de predicciones vs reales
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
        # Gráfico 2: Predicciones vs Valores reales (común para ambos tipos)
        ax2.scatter(y_test, y_pred, alpha=0.7)
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        ax2.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        ax2.set_xlabel('Valores Reales')
        ax2.set_ylabel('Predicciones')
        ax2.set_title('Predicciones vs Valores Reales')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            prepared_path = self._prepare_save_path(save_path, '.png')
            plt.savefig(prepared_path, dpi=300, bbox_inches='tight')
            print(f"   💾 Gráfico guardado en: {prepared_path}")
        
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
            Ruta para guardar la imagen (se agregará .html automáticamente si no tiene extensión)
        """
        if not self.is_trained:
            raise ValueError("El modelo no ha sido entrenado")
            
        y_pred = self.predict(X_test)
        
        if self.regression_type == 'simple':
            # Para regresión simple
            fig = make_subplots(
                rows=1, cols=2,
                subplot_titles=('Regresión Lineal Simple', 'Predicciones vs Valores Reales')
            )
            
            # Gráfico 1: Scatter plot con línea de regresión
            fig.add_trace(
                go.Scatter(
                    x=X_test.iloc[:, 0],
                    y=y_test,
                    mode='markers',
                    name='Datos reales',
                    marker=dict(opacity=0.7)
                ),
                row=1, col=1
            )
            
            fig.add_trace(
                go.Scatter(
                    x=X_test.iloc[:, 0],
                    y=y_pred,
                    mode='lines',
                    name='Línea de regresión',
                    line=dict(color='red', width=2)
                ),
                row=1, col=1
            )
            
        else:
            # Para regresión múltiple
            fig = make_subplots(
                rows=1, cols=1,
                subplot_titles=('Predicciones vs Valores Reales',)
            )
        
        # Gráfico de predicciones vs reales (común para ambos tipos)
        col_pos = 2 if self.regression_type == 'simple' else 1
        
        fig.add_trace(
            go.Scatter(
                x=y_test,
                y=y_pred,
                mode='markers',
                name='Predicciones',
                marker=dict(opacity=0.7)
            ),
            row=1, col=col_pos
        )
        
        # Línea diagonal
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        
        fig.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode='lines',
                name='Línea perfecta',
                line=dict(color='red', dash='dash', width=2)
            ),
            row=1, col=col_pos
        )
        
        # Actualizar layout
        fig.update_layout(
            height=500,
            showlegend=True,
            title_text="Análisis de Regresión Lineal"
        )
        
        if self.regression_type == 'simple':
            fig.update_xaxes(title_text=self.feature_names[0], row=1, col=1)
            fig.update_yaxes(title_text=self.target_name, row=1, col=1)
        
        fig.update_xaxes(title_text="Valores Reales", row=1, col=col_pos)
        fig.update_yaxes(title_text="Predicciones", row=1, col=col_pos)
        
        if save_path:
            prepared_path = self._prepare_save_path(save_path, '.html')
            try:
                fig.write_html(prepared_path)
                print(f"   💾 Gráfico interactivo guardado en: {prepared_path}")
            except Exception as e:
                print(f"   ⚠️ Error al guardar archivo: {e}")
                print(f"   💡 Asegúrate de que la ruta {save_path} sea válida y tengas permisos de escritura")
        
        fig.show()
    
    def generate_report(self, X_test, y_test):
        """
        Genera un reporte completo del análisis de regresión.
        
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
            
        report = {
            'regression_type': self.regression_type,
            'feature_names': self.feature_names,
            'target_name': self.target_name,
            'coefficients': self.get_model_coefficients(),
            'metrics': {
                'r2_score': self.calculate_r2_score(X_test, y_test),
                'mse': self.calculate_mse(X_test, y_test),
                'rmse': self.calculate_rmse(X_test, y_test),
                'mae': self.calculate_mae(X_test, y_test)
            },
            'sample_predictions': {
                'actual': y_test.head().tolist(),
                'predicted': self.predict(X_test.head()).tolist()
            }
        }
        
        return report
    
    def complete_analysis(self, X_train, X_test, y_train, y_test, 
                         visualization='matplotlib', save_plot=None, 
                         show_report=True):
        """
        Función principal que ejecuta el análisis completo de regresión lineal.
        
        Parameters:
        -----------
        X_train, X_test : pd.DataFrame
            Características de entrenamiento y prueba
        y_train, y_test : pd.Series
            Variable objetivo de entrenamiento y prueba
        visualization : str, default 'matplotlib'
            Tipo de visualización ('matplotlib' o 'plotly')
        save_plot : str, optional
            Ruta para guardar las visualizaciones
        show_report : bool, default True
            Mostrar reporte detallado
            
        Returns:
        --------
        dict : Reporte completo del análisis
        """
        print("🔍 Iniciando análisis de regresión lineal...")
        print("=" * 50)
        
        # 1. Validar inputs
        print("1. Validando datos de entrada...")
        self.validate_inputs(X_train, X_test, y_train, y_test)
        print("   ✅ Validación exitosa")
        
        # 2. Detectar tipo de regresión
        print("2. Detectando tipo de regresión...")
        reg_type = self.detect_regression_type(X_train)
        print(f"   📊 Tipo detectado: Regresión {reg_type}")
        
        # 3. Entrenar modelo
        print("3. Entrenando modelo...")
        self.train_model(X_train, y_train)
        print("   🎯 Modelo entrenado exitosamente")
        
        # 4. Generar reporte
        print("4. Generando métricas y reporte...")
        report = self.generate_report(X_test, y_test)
        
        if show_report:
            print("\n📋 REPORTE DE RESULTADOS")
            print("=" * 50)
            print(f"Tipo de regresión: {report['regression_type'].title()}")
            print(f"Características: {', '.join(report['feature_names'])}")
            print(f"Variable objetivo: {report['target_name']}")
            
            print("\n📊 Coeficientes del modelo:")
            if reg_type == 'simple':
                print(f"   Intercepto: {report['coefficients']['intercept']:.4f}")
                print(f"   Coeficiente ({report['coefficients']['feature']}): {report['coefficients']['coefficient']:.4f}")
            else:
                print(f"   Intercepto: {report['coefficients']['intercept']:.4f}")
                for feature, coef in report['coefficients']['coefficients'].items():
                    print(f"   {feature}: {coef:.4f}")
            
            print("\n📈 Métricas de evaluación:")
            print(f"   R² Score: {report['metrics']['r2_score']:.4f}")
            print(f"   MSE: {report['metrics']['mse']:.4f}")
            print(f"   RMSE: {report['metrics']['rmse']:.4f}")
            print(f"   MAE: {report['metrics']['mae']:.4f}")
        
        # 5. Generar visualizaciones
        print("5. Generando visualizaciones...")
        if visualization.lower() == 'matplotlib':
            self.plot_results_matplotlib(X_test, y_test, save_plot)
        elif visualization.lower() == 'plotly':
            self.plot_results_plotly(X_test, y_test, save_plot)
        else:
            print("   ⚠️ Tipo de visualización no reconocido. Usando matplotlib por defecto.")
            self.plot_results_matplotlib(X_test, y_test, save_plot)
        
        print("\n✅ Análisis completado exitosamente!")
        print("=" * 50)
        
        return report


# Función de conveniencia para uso rápido
def quick_linear_regression(X_train, X_test, y_train, y_test, 
                          visualization='matplotlib', save_plot=None):
    """
    Función de conveniencia para ejecutar análisis de regresión lineal rápidamente.
    
    Parameters:
    -----------
    X_train, X_test : pd.DataFrame
        Características de entrenamiento y prueba
    y_train, y_test : pd.Series
        Variable objetivo de entrenamiento y prueba
    visualization : str, default 'matplotlib'
        Tipo de visualización ('matplotlib' o 'plotly')
    save_plot : str, optional
        Ruta para guardar las visualizaciones
        
    Returns:
    --------
    tuple : (LinearRegressionSystem, dict)
        Sistema entrenado y reporte completo
    """
    system = LinearRegressionSystem()
    report = system.complete_analysis(
        X_train, X_test, y_train, y_test,
        visualization=visualization,
        save_plot=save_plot
    )
    
    return system, report


# Ejemplo de uso
if __name__ == "__main__":
    # Crear datos de ejemplo
    np.random.seed(42)
    n_samples = 100
    
    # Ejemplo de regresión simple
    print("🔬 EJEMPLO DE REGRESIÓN SIMPLE")
    print("=" * 50)
    
    X_simple = pd.DataFrame({
        'area': np.random.normal(100, 20, n_samples)
    })
    y_simple = pd.Series(
        2.5 * X_simple['area'] + 10 + np.random.normal(0, 10, n_samples),
        name='precio'
    )
    
    # División train/test
    split_idx = int(0.8 * n_samples)
    X_train_simple = X_simple[:split_idx]
    X_test_simple = X_simple[split_idx:]
    y_train_simple = y_simple[:split_idx]
    y_test_simple = y_simple[split_idx:]
    
    # Ejecutar análisis
    system_simple, report_simple = quick_linear_regression(
        X_train_simple, X_test_simple, y_train_simple, y_test_simple,
        visualization='matplotlib'
    )
    
    print("\n" + "="*70 + "\n")
    
    # Ejemplo de regresión múltiple
    print("🔬 EJEMPLO DE REGRESIÓN MÚLTIPLE")
    print("=" * 50)
    
    X_multiple = pd.DataFrame({
        'area': np.random.normal(100, 20, n_samples),
        'habitaciones': np.random.randint(1, 6, n_samples),
        'antiguedad': np.random.randint(0, 30, n_samples)
    })
    y_multiple = pd.Series(
        2.5 * X_multiple['area'] + 
        5000 * X_multiple['habitaciones'] - 
        200 * X_multiple['antiguedad'] + 
        10000 + np.random.normal(0, 5000, n_samples),
        name='precio_casa'
    )
    
    # División train/test
    X_train_multiple = X_multiple[:split_idx]
    X_test_multiple = X_multiple[split_idx:]
    y_train_multiple = y_multiple[:split_idx]
    y_test_multiple = y_multiple[split_idx:]
    
    # Ejecutar análisis
    system_multiple, report_multiple = quick_linear_regression(
        X_train_multiple, X_test_multiple, y_train_multiple, y_test_multiple,
        visualization='plotly'
    )
    
    
    """
    
    # Opción 1: Función rápida
system, report = quick_linear_regression(
    X_train, X_test, y_train, y_test,
    visualization='matplotlib'  # o 'plotly'
)

# Opción 2: Control total
system = LinearRegressionSystem()
report = system.complete_analysis(
    X_train, X_test, y_train, y_test,
    visualization='plotly',
    save_plot='results.html'
)
    
    """