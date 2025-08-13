"""
F1 Data Loaders
===============

Funciones para cargar datos desde las carpetas raw.
"""

import pandas as pd
import os
import glob
from typing import Dict, List, Optional
import logging

# Setup básico de logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

pd.set_option('display.max_columns', None)  # Muestra todas las columnas
pd.set_option('display.width', None)        # Ajusta el ancho para no truncar

# Configuración de rutas
BASE_DIR = r'D:\DOCUMENTOS\Bootcamp\Final_project\prediccion_f1'
DRIVERS_DIR = os.path.join(BASE_DIR, 'data', 'raw', 'drivers')
SESSIONS_DIR = os.path.join(BASE_DIR, 'data', 'raw', 'sessions')
FEATURES_DIR = os.path.join(BASE_DIR, 'data', 'features')


def load_driver_stats() -> pd.DataFrame:
    """
    Carga estadísticas históricas de pilotos
    
    Returns:
        DataFrame con datos de pilotos activos
    """
    try:
        filepath = os.path.join(DRIVERS_DIR, 'active_f1_drivers_dataset.csv')
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Archivo no encontrado: {filepath}")
        
        df = pd.read_csv(filepath)
        logger.info(f"✅ Driver stats cargadas: {len(df)} pilotos")
        
        return df
        
    except Exception as e:
        logger.error(f"❌ Error cargando driver stats: {e}")
        return pd.DataFrame()
    
def load_t1_features() -> pd.DataFrame:
    """
    Carga de features de Tier 1, criticas para las predicciones las carreras
    """
    try:
        filepath = os.path.join(FEATURES_DIR,"f1_features_tier1.csv")
        df = pd.read_csv(filepath)
        logger.info(f"✅ Features cargadas: {len(df)}")
        
        return df
    except Exception as e:
        logger.error(f"❌ Error cargando features: {e}")
        return pd.DataFrame()

def load_qualifying_data(year: int = 2025, gp_name: Optional[str] = None) -> pd.DataFrame:
    """
    Carga datos de qualifying (Q_results.csv)
    
    Args:
        year: Año de la temporada
        gp_name: Nombre específico del GP (opcional, si None carga todos)
    
    Returns:
        DataFrame con resultados de qualifying
    """
    try:
        year_dir = os.path.join(SESSIONS_DIR, str(year))
        
        if not os.path.exists(year_dir):
            raise FileNotFoundError(f"Directorio no encontrado: {year_dir}")
        
        qualifying_files = []
        
        if gp_name:
            # Cargar GP específico
            gp_dir = os.path.join(year_dir, gp_name)
            q_file = os.path.join(gp_dir, 'Q_results.csv')
            
            if os.path.exists(q_file):
                qualifying_files.append(q_file)
        else:
            # Cargar todos los GPs
            pattern = os.path.join(year_dir, '*', 'Q_results.csv')
            qualifying_files = glob.glob(pattern)
        
        if not qualifying_files:
            logger.warning(f"⚠️ No se encontraron archivos de qualifying")
            return pd.DataFrame()
        
        # Leer y combinar todos los archivos
        dfs = []
        for file in qualifying_files:
            df = pd.read_csv(file)
            dfs.append(df)
        
        combined_df = pd.concat(dfs, ignore_index=True)
        logger.info(f"✅ Qualifying data cargada: {len(combined_df)} registros de {len(qualifying_files)} GPs")
        
        return combined_df
        
    except Exception as e:
        logger.error(f"❌ Error cargando qualifying data: {e}")
        return pd.DataFrame()


def load_race_results(year: int = 2025, gp_name: Optional[str] = None) -> pd.DataFrame:
    """
    Carga resultados de carreras (R_results.csv)
    
    Args:
        year: Año de la temporada
        gp_name: Nombre específico del GP (opcional, si None carga todos)
    
    Returns:
        DataFrame con resultados de carreras
    """
    try:
        year_dir = os.path.join(SESSIONS_DIR, str(year))
        
        if not os.path.exists(year_dir):
            raise FileNotFoundError(f"Directorio no encontrado: {year_dir}")
        
        race_files = []
        
        if gp_name:
            # Cargar GP específico
            gp_dir = os.path.join(year_dir, gp_name)
            r_file = os.path.join(gp_dir, 'R_results.csv')
            
            if os.path.exists(r_file):
                race_files.append(r_file)
        else:
            # Cargar todos los GPs
            pattern = os.path.join(year_dir, '*', 'R_results.csv')
            race_files = glob.glob(pattern)
        
        if not race_files:
            logger.warning(f"⚠️ No se encontraron archivos de resultados de carrera")
            return pd.DataFrame()
        
        # Leer y combinar todos los archivos
        dfs = []
        for file in race_files:
            df = pd.read_csv(file)
            dfs.append(df)
        
        combined_df = pd.concat(dfs, ignore_index=True)
        logger.info(f"✅ Race results cargados: {len(combined_df)} registros de {len(race_files)} GPs")
        
        return combined_df
        
    except Exception as e:
        logger.error(f"❌ Error cargando race results: {e}")
        return pd.DataFrame()


# FUNCIONES AUXILIARES ÚTILES

def load_session_data(year: int, gp_name: str, session_type: str, data_type: str) -> pd.DataFrame:
    """
    Función genérica para cargar cualquier tipo de dato de sesión
    
    Args:
        year: Año
        gp_name: Nombre del GP
        session_type: Tipo de sesión (FP1, FP2, FP3, Q, R, S, SQ)
        data_type: Tipo de dato (results, laps, weather, telemetry, etc.)
    
    Returns:
        DataFrame con los datos solicitados
    """
    try:
        filepath = os.path.join(
            SESSIONS_DIR, 
            str(year), 
            gp_name, 
            f"{session_type}_{data_type}.csv"
        )
        
        if not os.path.exists(filepath):
            logger.warning(f"⚠️ Archivo no encontrado: {filepath}")
            return pd.DataFrame()
        
        df = pd.read_csv(filepath)
        logger.info(f"✅ Cargado {session_type}_{data_type}: {len(df)} registros")
        
        return df
        
    except Exception as e:
        logger.error(f"❌ Error cargando {session_type}_{data_type}: {e}")
        return pd.DataFrame()


def list_available_gps(year: int = 2025) -> List[str]:
    """
    Lista todos los GPs disponibles para un año
    
    Args:
        year: Año de la temporada
    
    Returns:
        Lista de nombres de GPs disponibles
    """
    try:
        year_dir = os.path.join(SESSIONS_DIR, str(year))
        
        if not os.path.exists(year_dir):
            return []
        
        gps = [d for d in os.listdir(year_dir) if os.path.isdir(os.path.join(year_dir, d))]
        gps.sort()
        
        logger.info(f"📁 GPs disponibles para {year}: {len(gps)}")
        return gps
        
    except Exception as e:
        logger.error(f"❌ Error listando GPs: {e}")
        return []


def get_data_summary() -> Dict:
    """
    Obtiene resumen de todos los datos disponibles
    
    Returns:
        Dict con estadísticas de datos disponibles
    """
    summary = {
        'drivers': {},
        'sessions': {}
    }
    
    try:
        # Driver stats
        driver_stats = load_driver_stats()
        summary['drivers'] = {
            'total_drivers': len(driver_stats),
            'available': not driver_stats.empty
        }
        
        # Sessions data
        gps = list_available_gps(2025)
        summary['sessions'] = {
            'year': 2025,
            'total_gps': len(gps),
            'gp_names': gps
        }
        
        logger.info(f"📊 Resumen: {len(driver_stats)} pilotos, {len(gps)} GPs")
        
    except Exception as e:
        logger.error(f"❌ Error creando resumen: {e}")
    
    return summary


# EJEMPLO DE USO
if __name__ == "__main__":
    # Ejemplo de cómo usar las funciones
    
    print("🏎️ F1 Data Loaders - Ejemplo de uso")
    print("=" * 50)
    
    # 1. Cargar datos de pilotos
    drivers = load_driver_stats()
    print(f"Pilotos cargados: {len(drivers)}")
    
    # 2. Listar GPs disponibles
    gps = list_available_gps(2025)
    print(f"GPs disponibles: {gps}")
    
    # 3. Cargar qualifying de todos los GPs
    qualifying = load_qualifying_data(2025)
    print(f"Registros de qualifying: {len(qualifying)}")
    
    # 4. Cargar resultados de carreras
    races = load_race_results(2025)
    print(f"Registros de carreras: {len(races)}")
    
    # 5. Ejemplo de sesión específica
    if gps:
        fp2_laps = load_session_data(2025, gps[0], 'FP2', 'laps')
        print(f"FP2 laps del primer GP: {len(fp2_laps)}")
    
    # 6. Resumen general
    summary = get_data_summary()
    print(f"Resumen: {summary}")