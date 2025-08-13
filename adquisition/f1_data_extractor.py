#!/usr/bin/env python3
"""
FastF1 Complete Data Extractor - CORREGIDO
==========================================

Script optimizado para extraer TODA la información disponible de FastF1
y almacenarla en CSVs para acceso rápido posterior.

Autor: Sistema de Valoración de Pilotos F1
Fecha: 2025-06-17
Versión: 2.0 - Corregido códigos de sesión
"""

import fastf1
import pandas as pd
import numpy as np
import os
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURACIÓN PRINCIPAL - MODIFICA AQUÍ LAS CARRERAS A PROCESAR
# =============================================================================

# 🏁 CARRERAS A ACTUALIZAR/CREAR
# Comenta las que ya están procesadas, descomenta las nuevas
RACES_TO_UPDATE = [
    # MARCH 2025
    # {"year": 2025, "gp_name": "Australian_Grand_Prix", "date": "2025-03-16"},
    # {"year": 2025, "gp_name": "Chinese_Grand_Prix", "date": "2025-03-23"},  # SPRINT WEEKEND
    
    # # APRIL 2025
    # {"year": 2025, "gp_name": "Japanese_Grand_Prix", "date": "2025-04-06"},
    # {"year": 2025, "gp_name": "Bahrain_Grand_Prix", "date": "2025-04-13"},
    # {"year": 2025, "gp_name": "Saudi_Arabian_Grand_Prix", "date": "2025-04-20"},
    
    # # MAY 2025
    # {"year": 2025, "gp_name": "Miami_Grand_Prix", "date": "2025-05-04"},  # SPRINT WEEKEND
    # {"year": 2025, "gp_name": "Emilia_Romagna_Grand_Prix", "date": "2025-05-18"},
    # {"year": 2025, "gp_name": "Monaco_Grand_Prix", "date": "2025-05-25"},
    
    # # JUNE 2025
    # {"year": 2025, "gp_name": "Spanish_Grand_Prix", "date": "2025-06-01"},
    # {"year": 2025, "gp_name": "Canadian_Grand_Prix", "date": "2025-06-15"},
    # {"year": 2025, "gp_name": "Austrian_Grand_Prix", "date": "2025-06-29"},
    
    # # JULY 2025
    {"year": 2025, "gp_name": "British_Grand_Prix", "date": "2025-07-06"},
    # {"year": 2025, "gp_name": "Belgian_Grand_Prix", "date": "2025-07-27"},  # SPRINT WEEKEND
    
    # # AUGUST 2025
    # {"year": 2025, "gp_name": "Hungarian_Grand_Prix", "date": "2025-08-03"},
    # # --- SUMMER BREAK ---
    # {"year": 2025, "gp_name": "Dutch_Grand_Prix", "date": "2025-08-31"},
    
    # # SEPTEMBER 2025
    # {"year": 2025, "gp_name": "Italian_Grand_Prix", "date": "2025-09-07"},
    # {"year": 2025, "gp_name": "Azerbaijan_Grand_Prix", "date": "2025-09-21"},
    
    # # OCTOBER 2025
    # {"year": 2025, "gp_name": "Singapore_Grand_Prix", "date": "2025-10-05"},
    # {"year": 2025, "gp_name": "United_States_Grand_Prix", "date": "2025-10-19"},  # SPRINT WEEKEND
    # {"year": 2025, "gp_name": "Mexican_Grand_Prix", "date": "2025-10-26"},
    
    # # NOVEMBER 2025
    # {"year": 2025, "gp_name": "Brazilian_Grand_Prix", "date": "2025-11-09"},  # SPRINT WEEKEND
    # {"year": 2025, "gp_name": "Las_Vegas_Grand_Prix", "date": "2025-11-22"},  # SATURDAY RACE
    # {"year": 2025, "gp_name": "Qatar_Grand_Prix", "date": "2025-11-30"},  # SPRINT WEEKEND
    
    # # DECEMBER 2025
    # {"year": 2025, "gp_name": "Abu_Dhabi_Grand_Prix", "date": "2025-12-07"},
]

# 🎯 TIPOS DE SESIÓN A EXTRAER - CÓDIGOS CORREGIDOS
SESSIONS_TO_EXTRACT = [
    'FP1',   # Practice 1 - ✅ CORREGIDO (era 'P1')
    'FP2',   # Practice 2 - ✅ CORREGIDO (era 'P2')
    'FP3',   # Practice 3 - ✅ CORREGIDO (era 'P3')
    'Q',     # Qualifying (Q1, Q2, Q3)
    'SQ',    # Sprint Qualifying
    'S',     # Sprint Race
    'R'      # Race
]

# 📁 CONFIGURACIÓN DE DIRECTORIOS
PROJECT_ROOT = r'D:\DOCUMENTOS\Bootcamp\Final_project\prediccion_f1'
CACHE_DIR = os.path.join(PROJECT_ROOT, 'data', 'cache')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'data', 'raw', 'sessions')
LOGS_DIR = os.path.join(PROJECT_ROOT, 'logs')

# =============================================================================
# CLASE PRINCIPAL DE EXTRACCIÓN
# =============================================================================

class F1CompleteDataExtractor:
    """
    Extractor completo de datos FastF1 con máximo detalle
    """
    
    def __init__(self):
        """Inicializa el extractor"""
        self.setup_logging()
        self.setup_directories()
        self.setup_fastf1()
        
        # Mapeo de rondas por fecha
        self.round_mapping = self._build_round_mapping()
        
        # Logs de extracción
        self.extraction_log = self._load_extraction_log()
        
        self.logger.info("F1CompleteDataExtractor inicializado")
    
    def setup_logging(self):
        """Configura sistema de logging avanzado"""
        os.makedirs(LOGS_DIR, exist_ok=True)
        
        # Configurar logging
        log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        
        # Logger principal
        self.logger = logging.getLogger('F1DataExtractor')
        self.logger.setLevel(logging.INFO)
        
        # Handler para archivo
        file_handler = logging.FileHandler(
            os.path.join(LOGS_DIR, f'extraction_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
        )
        file_handler.setFormatter(logging.Formatter(log_format))
        
        # Handler para consola
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(logging.Formatter(log_format))
        
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
    
    def setup_directories(self):
        """Crea estructura de directorios"""
        dirs_to_create = [OUTPUT_DIR, LOGS_DIR]
        
        for directory in dirs_to_create:
            os.makedirs(directory, exist_ok=True)
            
        self.logger.info(f"Directorios configurados: {OUTPUT_DIR}")
    
    def setup_fastf1(self):
        """Configura FastF1 con cache"""
        fastf1.Cache.enable_cache(CACHE_DIR)
        self.logger.info(f"FastF1 configurado con cache: {CACHE_DIR}")
    
    def _build_round_mapping(self) -> Dict[str, int]:
        """Construye mapeo de fechas a números de ronda"""
        return {
            '2025-03-16': 1,  # Australia
            '2025-03-23': 2,  # China
            '2025-04-06': 3,  # Japón
            '2025-04-13': 4,  # Baréin
            '2025-04-20': 5,  # Arabia Saudita
            '2025-05-04': 6,  # Miami
            '2025-05-18': 7,  # Emilia Romagna
            '2025-05-25': 8,  # Mónaco
            '2025-06-01': 9,  # España
            '2025-06-15': 10, # Canadá
            '2025-06-29': 11, # Austria
            '2025-07-06': 12, # Gran Bretaña
            '2025-07-27': 13, # Bélgica
            '2025-08-03': 14, # Hungría
            '2025-08-31': 15, # Países Bajos
            '2025-09-07': 16, # Italia
            '2025-09-21': 17, # Azerbaiyán
            '2025-10-05': 18, # Singapur
            '2025-10-19': 19, # Estados Unidos
            '2025-10-26': 20, # Ciudad de México
            '2025-11-09': 21, # São Paulo
            '2025-11-22': 22, # Las Vegas
            '2025-11-30': 23, # Catar
            '2025-12-07': 24  # Abu Dabi
        }
    
    def _load_extraction_log(self) -> Dict:
        """Carga log de extracciones previas"""
        log_file = os.path.join(OUTPUT_DIR, 'extraction_log.json')
        
        if os.path.exists(log_file):
            with open(log_file, 'r') as f:
                return json.load(f)
        
        return {
            'created': datetime.now().isoformat(),
            'last_updated': None,
            'extractions': {},
            'stats': {
                'total_races': 0,
                'total_sessions': 0,
                'total_files': 0
            }
        }
    
    def _save_extraction_log(self):
        """Guarda log de extracciones"""
        self.extraction_log['last_updated'] = datetime.now().isoformat()
        
        log_file = os.path.join(OUTPUT_DIR, 'extraction_log.json')
        with open(log_file, 'w') as f:
            json.dump(self.extraction_log, f, indent=2)
    
    def get_session_data(self, year: int, round_num: int, session_type: str) -> Optional[object]:
        """
        Carga datos de una sesión específica con códigos corregidos
        
        Args:
            year: Año
            round_num: Número de ronda
            session_type: Tipo de sesión ('FP1', 'FP2', 'FP3', 'Q', 'SQ', 'S', 'R')
        
        Returns:
            Session object o None si no existe
        """
        try:
            # Log detallado para debugging
            self.logger.info(f"    🔍 Intentando cargar {year} R{round_num:02d} {session_type}")
            
            session = fastf1.get_session(year, round_num, session_type)
            session.load()
            
            # Verificar que tiene datos
            if hasattr(session, 'laps') and session.laps is not None and not session.laps.empty:
                self.logger.info(f"    ✅ {session_type} cargada exitosamente: {len(session.laps)} vueltas")
            else:
                self.logger.info(f"    ⚠️  {session_type} cargada pero sin datos de vueltas")
            
            return session
            
        except Exception as e:
            # Log más específico del error
            error_msg = str(e)
            if "does not exist" in error_msg.lower():
                self.logger.info(f"    ⏭️  {session_type} no existe para este weekend")
            elif "invalid session type" in error_msg.lower():
                self.logger.warning(f"    ❌ Código de sesión inválido: {session_type}")
            else:
                self.logger.warning(f"    ❌ Error cargando {session_type}: {error_msg}")
            return None
    
    def extract_complete_session_data(self, session: object, session_type: str, year: int, gp_name: str) -> Dict[str, pd.DataFrame]:
        """
        Extrae TODOS los datos disponibles de una sesión
        
        Args:
            session: Session object de FastF1
            session_type: Tipo de sesión
            year: Año
            gp_name: Nombre del GP
        
        Returns:
            Dict con todos los DataFrames extraídos
        """
        extracted_data = {}
        
        try:
            # 1. INFORMACIÓN GENERAL DE LA SESIÓN
            session_info = {
                'year': year,
                'gp_name': gp_name,
                'session_type': session_type,
                'event_name': getattr(session.event, 'EventName', 'Unknown'),
                'event_date': getattr(session.event, 'EventDate', None),
                'session_date': session.date,
                'location': getattr(session.event, 'Location', 'Unknown'),
                'country': getattr(session.event, 'Country', 'Unknown'),
                'round_number': getattr(session.event, 'RoundNumber', 0),
                'extraction_timestamp': datetime.now().isoformat()
            }
            
            extracted_data['session_info'] = pd.DataFrame([session_info])
            
            # 2. DATOS DE LAPS (MUY DETALLADO)
            if hasattr(session, 'laps') and session.laps is not None and not session.laps.empty:
                laps_df = session.laps.copy()
                
                # Agregar información adicional
                laps_df['year'] = year
                laps_df['gp_name'] = gp_name
                laps_df['session_type'] = session_type
                laps_df['extraction_timestamp'] = datetime.now().isoformat()
                
                # Convertir timedelta a segundos para CSV
                for col in laps_df.columns:
                    if laps_df[col].dtype == 'timedelta64[ns]':
                        laps_df[f'{col}_seconds'] = laps_df[col].dt.total_seconds()
                
                extracted_data['laps'] = laps_df
                self.logger.info(f"      ✅ Laps extraídas: {len(laps_df)} registros")
            else:
                self.logger.info(f"      ⚠️  No hay datos de laps para {session_type}")
            
            # 3. RESULTADOS DE LA SESIÓN
            if hasattr(session, 'results') and session.results is not None and not session.results.empty:
                results_df = session.results.copy()
                results_df['year'] = year
                results_df['gp_name'] = gp_name
                results_df['session_type'] = session_type
                
                extracted_data['results'] = results_df
                self.logger.info(f"      ✅ Resultados extraídos: {len(results_df)} pilotos")
            
            # 4. DATOS METEOROLÓGICOS
            if hasattr(session, 'weather_data') and session.weather_data is not None and not session.weather_data.empty:
                weather_df = session.weather_data.copy()
                weather_df['year'] = year
                weather_df['gp_name'] = gp_name
                weather_df['session_type'] = session_type
                
                extracted_data['weather'] = weather_df
                self.logger.info(f"      ✅ Datos meteorológicos: {len(weather_df)} registros")
            
            # 5. TELEMETRÍA COMPLETA POR PILOTO (solo para sesiones con suficientes datos)
            if hasattr(session, 'laps') and session.laps is not None and not session.laps.empty and len(session.laps) > 10:
                all_telemetry = []
                drivers = session.laps['Driver'].unique()
                
                self.logger.info(f"      📡 Extrayendo telemetría de {len(drivers)} pilotos...")
                
                # Limitar número de vueltas por piloto para evitar archivos gigantes
                max_laps_per_driver = 20 if session_type in ['FP1', 'FP2', 'FP3'] else 50
                
                for driver in drivers:
                    try:
                        driver_laps = session.laps.pick_driver(driver)
                        
                        # Tomar una muestra representativa de vueltas
                        sample_laps = driver_laps.head(max_laps_per_driver)
                        
                        for lap_idx, lap in sample_laps.iterrows():
                            try:
                                # Obtener telemetría de esta vuelta
                                telemetry = lap.get_telemetry()
                                
                                if not telemetry.empty:
                                    # Agregar información contextual (muestreada para reducir tamaño)
                                    telemetry_sample = telemetry[::5]  # Tomar cada 5º punto
                                    
                                    telemetry_sample = telemetry_sample.copy()
                                    telemetry_sample['year'] = year
                                    telemetry_sample['gp_name'] = gp_name
                                    telemetry_sample['session_type'] = session_type
                                    telemetry_sample['driver'] = driver
                                    telemetry_sample['lap_number'] = lap['LapNumber']
                                    telemetry_sample['lap_time_seconds'] = lap['LapTime'].total_seconds() if pd.notna(lap['LapTime']) else None
                                    telemetry_sample['compound'] = lap['Compound']
                                    telemetry_sample['tyre_life'] = lap['TyreLife']
                                    telemetry_sample['stint'] = lap['Stint']
                                    telemetry_sample['is_personal_best'] = lap['IsPersonalBest']
                                    telemetry_sample['deleted'] = lap['Deleted']
                                    telemetry_sample['is_accurate'] = lap['IsAccurate']
                                    
                                    all_telemetry.append(telemetry_sample)
                                    
                            except Exception as e:
                                self.logger.debug(f"        Error en vuelta {lap['LapNumber']} de {driver}: {str(e)}")
                                continue
                                
                    except Exception as e:
                        self.logger.debug(f"        Error procesando {driver}: {str(e)}")
                        continue
                
                if all_telemetry:
                    telemetry_complete = pd.concat(all_telemetry, ignore_index=True)
                    extracted_data['telemetry'] = telemetry_complete
                    self.logger.info(f"      ✅ Telemetría completa: {len(telemetry_complete):,} puntos de {len(drivers)} pilotos")
            else:
                self.logger.info(f"      ⏭️  Saltando telemetría para {session_type} (pocos datos)")
            
            # 6. DATOS DE TRACK STATUS
            if hasattr(session, 'track_status') and session.track_status is not None and not session.track_status.empty:
                track_status_df = session.track_status.copy()
                track_status_df['year'] = year
                track_status_df['gp_name'] = gp_name
                track_status_df['session_type'] = session_type
                
                extracted_data['track_status'] = track_status_df
                self.logger.info(f"      ✅ Track status: {len(track_status_df)} eventos")
            
            # 7. MENSAJES DE RACE CONTROL
            if hasattr(session, 'race_control_messages') and session.race_control_messages is not None and not session.race_control_messages.empty:
                rc_messages_df = session.race_control_messages.copy()
                rc_messages_df['year'] = year
                rc_messages_df['gp_name'] = gp_name
                rc_messages_df['session_type'] = session_type
                
                extracted_data['race_control_messages'] = rc_messages_df
                self.logger.info(f"      ✅ Mensajes Race Control: {len(rc_messages_df)} mensajes")
            
        except Exception as e:
            self.logger.error(f"      ❌ Error extrayendo datos de sesión: {str(e)}")
        
        return extracted_data
    
    def save_session_data(self, data: Dict[str, pd.DataFrame], year: int, gp_name: str, session_type: str):
        """
        Guarda todos los datos de una sesión en archivos CSV separados
        
        Args:
            data: Dict con DataFrames
            year: Año
            gp_name: Nombre del GP
            session_type: Tipo de sesión
        """
        # Crear directorio para esta carrera
        race_dir = os.path.join(OUTPUT_DIR, str(year), f"{gp_name}")
        os.makedirs(race_dir, exist_ok=True)
        
        saved_files = []
        
        for data_type, df in data.items():
            if df is not None and not df.empty:
                filename = f"{session_type}_{data_type}.csv"
                filepath = os.path.join(race_dir, filename)
                
                try:
                    # Guardar CSV con máxima compatibilidad
                    df.to_csv(filepath, index=False, encoding='utf-8')
                    saved_files.append(filename)
                    
                    self.logger.info(f"        💾 Guardado: {filename} ({len(df)} registros)")
                    
                except Exception as e:
                    self.logger.error(f"        ❌ Error guardando {filename}: {str(e)}")
        
        return saved_files
    
    def extract_race_complete(self, race_config: Dict) -> Dict:
        """
        Extrae datos completos de todas las sesiones de una carrera
        
        Args:
            race_config: Dict con year, gp_name, date
        
        Returns:
            Dict con estadísticas de la extracción
        """
        year = race_config['year']
        gp_name = race_config['gp_name']
        race_date = race_config['date']
        
        # Obtener número de ronda
        round_num = self.round_mapping.get(race_date, 0)
        
        if round_num == 0:
            self.logger.error(f"No se encontró número de ronda para {race_date}")
            return {'success': False, 'reason': 'round_not_found'}
        
        self.logger.info(f"\n🏁 EXTRAYENDO: {year} R{round_num:02d} {gp_name}")
        self.logger.info(f"📅 Fecha: {race_date}")
        
        extraction_stats = {
            'race_key': f"{year}_{gp_name}",
            'year': year,
            'gp_name': gp_name,
            'round_number': round_num,
            'race_date': race_date,
            'sessions_extracted': {},
            'total_files': 0,
            'extraction_time': datetime.now().isoformat(),
            'success': True
        }
        
        # Procesar cada tipo de sesión
        for session_type in SESSIONS_TO_EXTRACT:
            self.logger.info(f"\n  📡 Procesando sesión: {session_type}")
            
            try:
                # Obtener datos de la sesión
                session = self.get_session_data(year, round_num, session_type)
                
                if session is None:
                    extraction_stats['sessions_extracted'][session_type] = {
                        'available': False,
                        'files_created': []
                    }
                    continue
                
                # Extraer todos los datos
                session_data = self.extract_complete_session_data(session, session_type, year, gp_name)
                
                # Guardar archivos solo si hay datos
                if session_data:
                    saved_files = self.save_session_data(session_data, year, gp_name, session_type)
                    
                    extraction_stats['sessions_extracted'][session_type] = {
                        'available': True,
                        'files_created': saved_files,
                        'data_types': list(session_data.keys())
                    }
                    extraction_stats['total_files'] += len(saved_files)
                    
                    self.logger.info(f"    ✅ {session_type} completada: {len(saved_files)} archivos")
                else:
                    extraction_stats['sessions_extracted'][session_type] = {
                        'available': True,
                        'files_created': [],
                        'data_types': [],
                        'note': 'sin_datos_extraibles'
                    }
                    self.logger.info(f"    ⚠️  {session_type} sin datos extraíbles")
                
            except Exception as e:
                self.logger.error(f"    ❌ Error en {session_type}: {str(e)}")
                extraction_stats['sessions_extracted'][session_type] = {
                    'available': False,
                    'error': str(e),
                    'files_created': []
                }
        
        # Actualizar log de extracciones
        self.extraction_log['extractions'][f"{year}_{gp_name}"] = extraction_stats
        self.extraction_log['stats']['total_races'] += 1
        self.extraction_log['stats']['total_files'] += extraction_stats['total_files']
        
        self.logger.info(f"\n✅ Carrera completada: {extraction_stats['total_files']} archivos creados")
        
        return extraction_stats
    
    def run_extraction(self):
        """
        Ejecuta la extracción completa según la configuración
        """
        self.logger.info("=" * 80)
        self.logger.info("🚀 INICIANDO EXTRACCIÓN COMPLETA DE DATOS F1")
        self.logger.info("=" * 80)
        self.logger.info(f"📁 Directorio de salida: {OUTPUT_DIR}")
        self.logger.info(f"🏁 Carreras a procesar: {len(RACES_TO_UPDATE)}")
        self.logger.info(f"📡 Tipos de sesión: {', '.join(SESSIONS_TO_EXTRACT)}")
        self.logger.info(f"🔧 Códigos corregidos: FP1, FP2, FP3 (antes P1, P2, P3)")
        
        start_time = datetime.now()
        total_stats = {
            'races_processed': 0,
            'races_failed': 0,
            'total_files_created': 0,
            'start_time': start_time.isoformat()
        }
        
        # Procesar cada carrera
        for i, race_config in enumerate(RACES_TO_UPDATE, 1):
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"CARRERA {i}/{len(RACES_TO_UPDATE)}: {race_config['gp_name']}")
            self.logger.info(f"{'='*60}")
            
            try:
                extraction_result = self.extract_race_complete(race_config)
                
                if extraction_result['success']:
                    total_stats['races_processed'] += 1
                    total_stats['total_files_created'] += extraction_result['total_files']
                else:
                    total_stats['races_failed'] += 1
                    
            except Exception as e:
                self.logger.error(f"❌ Error fatal procesando {race_config['gp_name']}: {str(e)}")
                total_stats['races_failed'] += 1
        
        # Guardar log actualizado
        self._save_extraction_log()
        
        # Estadísticas finales
        end_time = datetime.now()
        total_time = end_time - start_time
        
        self.logger.info("\n" + "=" * 80)
        self.logger.info("🏆 EXTRACCIÓN COMPLETADA")
        self.logger.info("=" * 80)
        self.logger.info(f"⏱️  Tiempo total: {total_time}")
        self.logger.info(f"✅ Carreras procesadas: {total_stats['races_processed']}")
        self.logger.info(f"❌ Carreras fallidas: {total_stats['races_failed']}")
        self.logger.info(f"📁 Archivos creados: {total_stats['total_files_created']}")
        self.logger.info(f"💾 Datos guardados en: {OUTPUT_DIR}")
        
        return total_stats

# =============================================================================
# EJECUCIÓN PRINCIPAL
# =============================================================================

def main():
    """Función principal"""
    print("\n" + "🏎️ " * 20)
    print("FastF1 Complete Data Extractor v2.0")
    print("✅ CÓDIGOS DE SESIÓN CORREGIDOS")
    print("🏎️ " * 20)
    
    try:
        # Crear extractor
        extractor = F1CompleteDataExtractor()
        
        # Ejecutar extracción
        results = extractor.run_extraction()
        
        print(f"\n🎉 ¡Extracción completada!")
        print(f"📊 {results['races_processed']} carreras procesadas")
        print(f"📁 {results['total_files_created']} archivos CSV creados")
        print(f"💾 Datos disponibles en: {OUTPUT_DIR}")
        
        return True
        
    except KeyboardInterrupt:
        print("\n⏹️  Extracción interrumpida por el usuario")
        return False
        
    except Exception as e:
        print(f"\n❌ Error fatal: {str(e)}")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)