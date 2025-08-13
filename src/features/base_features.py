import pandas as pd
import numpy as np
import sys
import os

# Agregar la carpeta raíz del proyecto al path
project_root = r'D:\DOCUMENTOS\Bootcamp\Final_project\prediccion_f1'
if project_root not in sys.path:
    sys.path.append(project_root)
    
# En un notebook o script
from src.data_processing.loaders import load_driver_stats, load_qualifying_data, load_race_results, get_data_summary
from src.utils.python_display import configure_display
configure_display()

# Cargar datos de pilotos
drivers_df = load_driver_stats()
print(f"Pilotos: {len(drivers_df)}")

# Cargar qualifying de todos los GPs
qualifying_df = load_qualifying_data()
print(f"Qualifying records: {len(qualifying_df)}")

# Cargar resultados de carreras
race_df = load_race_results()
print(f"Race records: {len(race_df)}")

output_dir = os.path.join(project_root, "data", "df")
os.makedirs(output_dir, exist_ok=True)

drivers_df.to_csv(os.path.join(output_dir, "drivers_df.csv"), index=False)
qualifying_df.to_csv(os.path.join(output_dir, "qualifying_df.csv"), index=False)
race_df.to_csv(os.path.join(output_dir, "race_df.csv"), index=False)

def get_historical_race_results(race_df, current_gp, race_order, driver_name=None, team_name=None):
    """Obtener resultados históricos hasta la carrera anterior"""
    current_race_num = race_order.get(current_gp, 999)
    
    # Filtrar solo carreras anteriores
    historical_races = []
    for gp, race_num in race_order.items():
        if race_num < current_race_num:
            historical_races.append(gp)
    
    if not historical_races:
        return pd.DataFrame()
    
    historical_df = race_df[race_df['gp_name'].isin(historical_races)].copy()
    
    # Usar nombres corregidos si existe la columna
    name_col = 'FullName_corrected' if 'FullName_corrected' in historical_df.columns else 'FullName'
    
    if driver_name:
        historical_df = historical_df[historical_df[name_col] == driver_name]
    if team_name:
        historical_df = historical_df[historical_df['TeamName'] == team_name]
    
    return historical_df

def calculate_driver_season_avg_position(race_df, current_gp, race_order, driver_name):
    """Calcular posición promedio del piloto en la temporada hasta carrera anterior"""
    historical_df = get_historical_race_results(race_df, current_gp, race_order, driver_name=driver_name)
    
    if historical_df.empty:
        return np.nan
    
    # Usar posición final, excluyendo DNFs (Position > 20 o Status != 'Finished')
    finished_races = historical_df[
        (historical_df['Status'] == 'Finished') & 
        (historical_df['Position'] <= 20) &
        (pd.notna(historical_df['Position']))
    ]
    
    if finished_races.empty:
        return np.nan
    
    return finished_races['Position'].mean()

def calculate_team_avg_race_position(race_df, current_gp, race_order, team_name):
    """Calcular posición promedio del equipo hasta carrera anterior"""
    historical_df = get_historical_race_results(race_df, current_gp, race_order, team_name=team_name)
    
    if historical_df.empty:
        return np.nan
    
    # Usar posición final, excluyendo DNFs
    finished_races = historical_df[
        (historical_df['Status'] == 'Finished') & 
        (historical_df['Position'] <= 20) &
        (pd.notna(historical_df['Position']))
    ]
    
    if finished_races.empty:
        return np.nan
    
    return finished_races['Position'].mean()

def calculate_driver_recent_form(race_df, current_gp, race_order, driver_name, num_races=3):
    """Calcular form reciente del piloto (últimas N carreras)"""
    historical_df = get_historical_race_results(race_df, current_gp, race_order, driver_name=driver_name)
    
    if historical_df.empty:
        return np.nan
    
    # Ordenar por carrera y tomar las últimas N
    historical_df['race_order'] = historical_df['gp_name'].map(race_order)
    historical_df = historical_df.sort_values('race_order')
    
    recent_races = historical_df.tail(num_races)
    finished_races = recent_races[
        (recent_races['Status'] == 'Finished') & 
        (recent_races['Position'] <= 20) &
        (pd.notna(recent_races['Position']))
    ]
    
    if finished_races.empty:
        return np.nan
    
    return finished_races['Position'].mean()

def fix_f1_data():
    """Corregir problemas de matching de nombres y re-procesar features COMPLETAS"""
    
    print("🔧 CORRIGIENDO DATOS F1 - VERSIÓN COMPLETA")
    print("="*60)
    
    print(f"📊 Datos cargados:")
    print(f"   Drivers: {len(drivers_df)} registros")
    print(f"   Qualifying: {len(qualifying_df)} registros")
    print(f"   Race: {len(race_df)} registros")
    
    # 1. CORREGIR NOMBRES INCONSISTENTES
    print(f"\n🔧 Corrigiendo nombres inconsistentes...")
    
    # Crear diccionario de correcciones de nombres
    name_corrections = {
        'Andrea Kimi Antonelli': 'Kimi Antonelli',  # Qualifying → Drivers
        # Agregar más correcciones si aparecen
    }
    
    # Aplicar correcciones en qualifying
    qualifying_df['FullName_corrected'] = qualifying_df['FullName'].replace(name_corrections)
    
    # Aplicar correcciones en race
    race_df['FullName_corrected'] = race_df['FullName'].replace(name_corrections)
    
    # Verificar correcciones
    print(f"   ✅ Correcciones aplicadas: {len(name_corrections)}")
    
    # 2. VERIFICAR MATCHING POST-CORRECCIÓN
    qualifying_names = set(qualifying_df['FullName_corrected'].unique())
    driver_names = set(drivers_df['Driver name'].unique())
    race_names = set(race_df['FullName_corrected'].unique())
    
    print(f"\n📊 MATCHING POST-CORRECCIÓN:")
    print(f"   Qualifying names: {len(qualifying_names)}")
    print(f"   Driver dataset names: {len(driver_names)}")
    print(f"   Race names: {len(race_names)}")
    
    # Verificar si aún hay nombres sin match
    no_match_quali = qualifying_names - driver_names
    no_match_race = race_names - driver_names
    
    if no_match_quali:
        print(f"   ⚠️  Qualifying sin match: {no_match_quali}")
    if no_match_race:
        print(f"   ⚠️  Race sin match: {no_match_race}")
    else:
        print(f"   ✅ Todos los nombres hacen match!")
    
    # 3. RE-CREAR FEATURES CON NOMBRES CORREGIDOS
    print(f"\n🔧 Re-creando features COMPLETAS con nombres corregidos...")
    
    # Usar las funciones del código original pero con nombres corregidos
    features_list = []
    
    # Obtener carreras únicas
    races = sorted(qualifying_df['gp_name'].unique())
    race_order = {race: idx for idx, race in enumerate(races, 1)}
    
    print(f"   📊 Procesando {len(races)} carreras...")
    
    # Convertir tiempos a segundos
    def time_to_seconds(time_str):
        if pd.isna(time_str) or time_str == '':
            return np.nan
        try:
            if 'days' in str(time_str):
                time_part = str(time_str).split(' ', 2)[-1]
            else:
                time_part = str(time_str)
            time_delta = pd.to_timedelta(time_part)
            return time_delta.total_seconds()
        except:
            return np.nan
    
    # Convertir tiempos
    for col in ['Q1', 'Q2', 'Q3']:
        qualifying_df[f'{col}_seconds'] = qualifying_df[col].apply(time_to_seconds)
    
    # Procesar cada carrera
    for gp_name in races:
        print(f"   🏁 Procesando {gp_name}...")
        
        # Filtrar qualifying de esta carrera
        gp_qualifying = qualifying_df[qualifying_df['gp_name'] == gp_name].copy()
        
        if gp_qualifying.empty:
            continue
        
        # Calcular pole time
        all_times = []
        for _, row in gp_qualifying.iterrows():
            times = [row['Q1_seconds'], row['Q2_seconds'], row['Q3_seconds']]
            valid_times = [t for t in times if not pd.isna(t)]
            if valid_times:
                all_times.append(min(valid_times))
        
        pole_time = min(all_times) if all_times else np.nan
        
        # Calcular championship positions
        team_championship_pos = calculate_team_championship_position_fixed(race_df, gp_name, race_order)
        
        # Procesar cada piloto
        for _, q_row in gp_qualifying.iterrows():
            driver_name_corrected = q_row['FullName_corrected']
            team_name = q_row['TeamName']
            
            # Buscar en drivers dataset usando nombre corregido
            driver_data = drivers_df[drivers_df['Driver name'] == driver_name_corrected]
            if driver_data.empty:
                print(f"      ⚠️  No se encontró {driver_name_corrected} en drivers dataset")
                continue
            
            driver_data = driver_data.iloc[0]
            
            # Calcular todas las features - VERSIÓN COMPLETA
            features = calculate_all_features_complete(
                q_row, driver_data, team_name, gp_name, race_order, 
                gp_qualifying, race_df, pole_time, team_championship_pos
            )
            
            features['driver_name'] = driver_name_corrected  # Usar nombre corregido
            features_list.append(features)
    
    # Crear DataFrame final
    features_df_fixed = pd.DataFrame(features_list)
    
    print(f"\n✅ FEATURES COMPLETAS RE-CREADAS:")
    print(f"   📊 Total registros: {len(features_df_fixed)}")
    print(f"   👥 Pilotos únicos: {features_df_fixed['driver_name'].nunique()}")
    print(f"   🏁 Carreras: {features_df_fixed['gp_name'].nunique()}")
    
    # Verificar completitud de features
    print(f"\n📋 COMPLETITUD DE FEATURES:")
    feature_cols = [col for col in features_df_fixed.columns if col not in ['driver_name', 'team_name', 'gp_name']]
    
    for col in feature_cols:
        missing_count = features_df_fixed[col].isna().sum()
        missing_pct = (missing_count / len(features_df_fixed)) * 100
        status = "✅" if missing_pct < 20 else "⚠️" if missing_pct < 50 else "❌"
        print(f"   {status} {col}: {100-missing_pct:.1f}% completo")
    
    # Guardar datos corregidos
    output_path = "D:/DOCUMENTOS/Bootcamp/Final_project/prediccion_f1/data/features/f1_features_tier1.csv"
    features_df_fixed.to_csv(output_path, index=False)
    print(f"   💾 Guardado en: {output_path}")
    
    return features_df_fixed

def calculate_team_championship_position_fixed(race_df, current_gp, race_order):
    """Versión corregida del cálculo de championship positions"""
    current_race_num = race_order.get(current_gp, 999)
    
    # Filtrar carreras anteriores
    historical_races = [gp for gp, num in race_order.items() if num < current_race_num]
    
    if not historical_races:
        return {}
    
    historical_df = race_df[race_df['gp_name'].isin(historical_races)].copy()
    
    # Usar nombres corregidos si existe la columna
    name_col = 'FullName_corrected' if 'FullName_corrected' in historical_df.columns else 'FullName'
    
    # Sumar puntos por equipo
    team_points = historical_df.groupby('TeamName')['Points'].sum().reset_index()
    team_points = team_points.sort_values('Points', ascending=False).reset_index(drop=True)
    team_points['championship_position'] = team_points.index + 1
    
    return dict(zip(team_points['TeamName'], team_points['championship_position']))

def calculate_all_features_complete(q_row, driver_data, team_name, gp_name, race_order, 
                                  gp_qualifying, race_df, pole_time, team_championship_pos):
    """Calcular TODAS las features para un piloto (versión COMPLETA)"""
    
    driver_name_corrected = q_row['FullName_corrected']
    
    # Feature 1: Grid Position
    grid_position = q_row['Position']
    
    # Feature 2: Best Gap to Pole
    times = [q_row['Q1_seconds'], q_row['Q2_seconds'], q_row['Q3_seconds']]
    valid_times = [t for t in times if not pd.isna(t)]
    best_gap_to_pole = np.nan
    if valid_times and not pd.isna(pole_time):
        best_time = min(valid_times)
        best_gap_to_pole = best_time - pole_time
    
    # Features 3-5: Driver historical stats
    total_races = driver_data['Race starts']
    driver_win_percentage = (driver_data['Race wins'] / total_races * 100) if total_races > 0 else 0
    driver_podium_percentage = (driver_data['Total_Podios'] / total_races * 100) if total_races > 0 else 0
    driver_dnf_rate = (driver_data['DNF'] / total_races * 100) if total_races > 0 else 0
    
    # Feature 6: Qualifying Progression
    qualifying_progression = np.nan
    if not pd.isna(q_row['Q1_seconds']):
        if valid_times:
            best_time = min(valid_times)
            qualifying_progression = q_row['Q1_seconds'] - best_time
    
    # Feature 7: Teammate Gap
    teammates = gp_qualifying[
        (gp_qualifying['TeamName'] == team_name) & 
        (gp_qualifying['FullName_corrected'] != driver_name_corrected)
    ]
    
    teammate_quali_gap = np.nan
    if not teammates.empty and valid_times:
        teammate = teammates.iloc[0]
        teammate_times = [teammate['Q1_seconds'], teammate['Q2_seconds'], teammate['Q3_seconds']]
        teammate_valid = [t for t in teammate_times if not pd.isna(t)]
        
        if teammate_valid:
            driver_best = min(valid_times)
            teammate_best = min(teammate_valid)
            teammate_quali_gap = driver_best - teammate_best
    
    # Features 8-11: Features temporales COMPLETAS
    driver_season_avg_position = calculate_driver_season_avg_position(race_df, gp_name, race_order, driver_name_corrected)
    team_avg_race_position = calculate_team_avg_race_position(race_df, gp_name, race_order, team_name)
    driver_recent_form = calculate_driver_recent_form(race_df, gp_name, race_order, driver_name_corrected)
    team_championship_position = team_championship_pos.get(team_name, np.nan)
    
    return {
        'team_name': team_name,
        'gp_name': gp_name,
        'grid_position': grid_position,
        'best_gap_to_pole': best_gap_to_pole,
        'driver_win_percentage': driver_win_percentage,
        'driver_podium_percentage': driver_podium_percentage,
        'driver_dnf_rate': driver_dnf_rate,
        'qualifying_progression': qualifying_progression,
        'teammate_quali_gap': teammate_quali_gap,
        'driver_season_avg_position': driver_season_avg_position,
        'team_avg_race_position': team_avg_race_position,
        'driver_recent_form': driver_recent_form,
        'team_championship_position': team_championship_position
    }

if __name__ == "__main__":
    fixed_df = fix_f1_data()
    print(f"\n🎉 ¡Corrección COMPLETA completada!")
    print(f"💡 Ahora tienes TODAS las 11 features Tier 1 calculadas correctamente")
    
    # Mostrar ejemplo de datos
    print(f"\n👀 EJEMPLO DE FEATURES CALCULADAS:")
    if not fixed_df.empty:
        sample_row = fixed_df.iloc[0]
        print(f"   Piloto: {sample_row['driver_name']}")
        print(f"   Equipo: {sample_row['team_name']}")
        print(f"   GP: {sample_row['gp_name']}")
        print(f"   Grid: P{sample_row['grid_position']}")
        print(f"   Gap to pole: {sample_row['best_gap_to_pole']:.3f}s")
        print(f"   Season avg: {sample_row['driver_season_avg_position']}")
        print(f"   Recent form: {sample_row['driver_recent_form']}")