import time
import csv
import re
import os
import json
import concurrent.futures
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, NoSuchElementException, StaleElementReferenceException
from webdriver_manager.chrome import ChromeDriverManager
import unicodedata
from tqdm import tqdm
import pandas as pd
import numpy as np
import datetime

# =============================================
# Part 0: Automated Driver List Fetching
# =============================================

def get_drivers_from_season(driver, url: str, timeout: int = 10) -> list[str]:
    """Fetch drivers from a specific Pitwall season URL"""
    driver.get(url)
    wait = WebDriverWait(driver, timeout)
    table = wait.until(EC.presence_of_element_located((
        By.XPATH,
        "//h3[contains(., 'standings')]/following::table[1]"
    )))
    cells = table.find_elements(By.CSS_SELECTOR, "tbody tr td:nth-child(2) a")
    return [c.text.strip() for c in cells]

def fetch_active_drivers(save_to_file=True):
    """Fetch and save active F1 drivers from Pitwall"""
    # Initialize a new driver for fetching active drivers
    options = webdriver.ChromeOptions()
    options.add_argument("--headless")
    driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)
    
    seasons = [
        #"https://pitwall.app/seasons/2024-formula-1-world-championship",
        "https://pitwall.app/seasons/2025-formula-1-world-championship",
    ]
    
    all_drivers = set()
    try:
        for url in seasons:
            drivers = get_drivers_from_season(driver, url)
            all_drivers.update(drivers)
    finally:
        driver.quit()
    
    # Convert to sorted list
    drivers_list = sorted(all_drivers)
    
    # Fix the name for Zhou Guanyu
    drivers_list = [name.replace("Guanyu Zhou", "Zhou Guanyu") if name == "Guanyu Zhou" else name for name in drivers_list]
    
    # Save to JSON if requested
    if save_to_file:
        with open(active_drivers_json, "w", encoding="utf-8") as f:
            json.dump(drivers_list, f, ensure_ascii=False, indent=2)
        print(f"Saved {len(drivers_list)} drivers to '{active_drivers_json}'")
    
    return drivers_list

# =============================================
# Part 1: Scraping Functions
# =============================================

# Define base directory and file paths
BASE_DIR = r'D:\DOCUMENTOS\Bootcamp\Final_project\prediccion_f1'
DRIVERS_DIR = os.path.join(BASE_DIR, 'data', 'raw', 'drivers')

# Create directory if it doesn't exist
os.makedirs(DRIVERS_DIR, exist_ok=True)

# Define file paths
active_drivers_json = os.path.join(DRIVERS_DIR, 'active_drivers_list.json')
wiki_csv = os.path.join(DRIVERS_DIR, 'active_f1_drivers_wiki.csv')
pitwall_csv = os.path.join(DRIVERS_DIR, 'active_f1_drivers_pitwall.csv')
combined_csv = os.path.join(DRIVERS_DIR, 'active_f1_drivers_combined.csv')
backup_json = os.path.join(DRIVERS_DIR, 'active_drivers_backup.json')
final_dataset_csv = os.path.join(DRIVERS_DIR, 'active_f1_drivers_dataset.csv')

# Define columns for each CSV
wiki_columns = [
    'Driver name', 'Nationality', 'Seasons competed', 'Drivers Championships',
    'Race entries', 'Race starts', 'Pole positions', 'Race wins', 'Podiums',
    'Fastest laps', 'Points'
]

pitwall_columns = [
    'Driver name', 'Nombre_Completo', 'Total_Poles', 'Total_Podios', 'Primera_Carrera',
    'Última_Carrera', 'Victorias_Sprint', 'DNF', 'DNS', 'Vueltas_Rápidas',
    'Vueltas_Carrera', 'Carreras_Lideradas', 'Vueltas_Lideradas', 'Puntos',
    'Primera_Pole', 'Última_Pole', 'Equipo_Actual', 'Primer_Podio', 'Último_Podio',
    'Porcentaje_Podios', 'Máximo_Podios_Temporada', 'Racha_Podios', 'Primera_Victoria',
    'Última_Victoria', 'Porcentaje_Victorias', 'Victorias_Desde_Pole',
    'Máximo_Victorias_Temporada', 'Racha_Victorias'
]

combined_columns = [
    'Driver name', 'Nationality', 'Podiums', 'Nombre', 'Nombre_Completo', 
    'Seasons competed', 'Drivers Championships', 'Race entries', 'Race starts', 
    'Pole positions', 'Race wins', 'Fastest laps', 'Points', 'Total_Poles', 
    'Total_Podios', 'Primera_Carrera', 'Última_Carrera', 'Victorias_Sprint', 
    'DNF', 'DNS', 'Vueltas_Rápidas', 'Vueltas_Carrera', 'Carreras_Lideradas', 
    'Vueltas_Lideradas', 'Puntos', 'Primera_Pole', 'Última_Pole', 'Equipo_Actual', 
    'Primer_Podio', 'Último_Podio', 'Porcentaje_Podios', 'Máximo_Podios_Temporada', 
    'Racha_Podios', 'Primera_Victoria', 'Última_Victoria', 'Porcentaje_Victorias', 
    'Victorias_Desde_Pole', 'Máximo_Victorias_Temporada', 'Racha_Victorias'
]

# Function to read active drivers list
def read_active_drivers():
    try:
        with open(active_drivers_json, 'r', encoding='utf-8') as f:
            active_drivers = json.load(f)
        print(f"Successfully loaded {len(active_drivers)} active drivers from JSON file")
        return active_drivers
    except Exception as e:
        print(f"Error reading active drivers list: {str(e)}")
        print("Fetching active drivers from Pitwall...")
        return fetch_active_drivers(save_to_file=True)

# Function to initialize Chrome driver
def init_driver(headless=True):
    options = webdriver.ChromeOptions()
    if headless:
        options.add_argument('--headless=new')
    
    # Performance optimization options
    options.add_argument('--no-sandbox')
    options.add_argument('--disable-dev-shm-usage')
    options.add_argument('--disable-gpu')
    options.add_argument('--disable-extensions')
    options.add_argument('--disable-images')
    options.add_argument('--blink-settings=imagesEnabled=false')
    options.add_argument('--window-size=1920,1080')
    options.add_argument('--disable-infobars')
    options.add_argument('--disable-notifications')
    options.add_argument('--disable-popup-blocking')
    
    options.add_experimental_option('prefs', {
        'profile.default_content_setting_values': {
            'images': 2,
            'plugins': 2,
            'popups': 2,
            'geolocation': 2,
            'notifications': 2,
            'auto_select_certificate': 2,
            'fullscreen': 2,
            'mouselock': 2,
            'mixed_script': 2,
            'media_stream': 2,
            'media_stream_mic': 2,
            'media_stream_camera': 2,
            'protocol_handlers': 2,
            'ppapi_broker': 2,
            'automatic_downloads': 2,
            'midi_sysex': 2,
            'push_messaging': 2,
            'ssl_cert_decisions': 2,
        }
    })
    
    service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service, options=options)
    return driver

# Function to clean text
def clean_text(text):
    # Normalize text (remove accents)
    text = unicodedata.normalize('NFKD', text).encode('ASCII', 'ignore').decode('utf-8')
    # Remove any non-alphanumeric characters, spaces or hyphens
    text = re.sub(r'[^a-zA-Z0-9\s\-]', '', text)
    return text.strip()

# Function to get data from Wikipedia and filter for active drivers
def get_wikipedia_drivers(active_drivers_list):
    print("Starting Wikipedia scraping for active drivers...")
    driver = init_driver(headless=True)
    drivers_data = []
    
    try:
        # Open Wikipedia page
        driver.get("https://en.wikipedia.org/wiki/List_of_Formula_One_drivers")
        
        # Wait for the page to load
        WebDriverWait(driver, 15).until(
            EC.presence_of_element_located((By.TAG_NAME, "body"))
        )
        
        print("Page loaded, searching for main table...")
        
        # Find the main table
        table = None
        tables = driver.find_elements(By.CSS_SELECTOR, "table.wikitable")
        
        print(f"Found {len(tables)} tables on the page")
        
        for i, t in enumerate(tables):
            try:
                headers = t.find_elements(By.TAG_NAME, "th")
                header_texts = [h.text.strip() for h in headers]
                
                print(f"Table {i+1}: {header_texts[:5]}")
                
                if any("driver" in h.lower() for h in header_texts) and any("national" in h.lower() for h in header_texts):
                    table = t
                    print(f"Found drivers table! (Table {i+1})")
                    break
            except Exception as e:
                print(f"Error examining table {i+1}: {str(e)}")
                continue
        
        if table is None:
            print("Main drivers table not found. Trying alternative method...")
            try:
                table = driver.find_element(By.XPATH, "//table[contains(@class, 'wikitable')][.//th[contains(text(), 'Driver') or contains(text(), 'Name')]]")
                print("Table found with alternative method")
            except:
                print("Could not find table with any method")
                return []
        
        print("Extracting rows from table...")
        rows = table.find_elements(By.TAG_NAME, "tr")
        
        # Count how many rows the table has
        total_rows = len(rows) - 1  # Exclude header row
        print(f"Total number of rows: {total_rows}")
        
        # Determine column indices based on headers
        header_row = rows[0]
        header_cells = header_row.find_elements(By.TAG_NAME, "th")
        headers = [cell.text.strip() for cell in header_cells]
        print(f"Table headers: {headers}")
        
        # Map column indices with multiple possible variants for each name
        indices = {}
        column_mapping = {
            "Driver": ["Driver", "Name", "Driver(s)"],
            "Nationality": ["Nationality", "Nation"],
            "Seasons": ["Seasons", "Seasons competed", "Year(s)"],
            "Championships": ["Championships", "Drivers Championships", "World Championships", "WDC", "Titles"],
            "Entries": ["Entries", "Race entries", "Grand Prix entered", "Grands Prix entered"],
            "Starts": ["Starts", "Race starts", "Races", "Grands Prix started"],
            "Poles": ["Poles", "Pole positions", "Pole position"],
            "Wins": ["Wins", "Race wins", "Grand Prix wins", "Victories"],
            "Podiums": ["Podiums", "Podium finishes"],
            "Fastest laps": ["Fastest laps", "FL", "Fastest Laps"],
            "Points": ["Points", "Career points"]
        }

        # Find indices for each column type
        for col_type, possible_names in column_mapping.items():
            indices[col_type] = -1
            for possible_name in possible_names:
                for i, header in enumerate(headers):
                    if possible_name.lower() in header.lower():
                        indices[col_type] = i
                        print(f"Column '{col_type}' found as '{header}' at position {i}")
                        break
                if indices[col_type] != -1:
                    break
        
        # Check if we found the main columns
        required_columns = ["Driver", "Nationality", "Entries", "Starts", "Poles", "Wins"]
        missing_columns = [col for col in required_columns if indices.get(col, -1) == -1]
        if missing_columns:
            print(f"WARNING: These essential columns were not found: {missing_columns}")
            print(f"Available headers: {headers}")
        else:
            print("All essential columns found")
        
        # Check if we found the driver name column
        driver_idx = indices.get("Driver", -1)
        if driver_idx == -1:
            print("Could not find driver name column")
            return []
        
        # Process rows with progress bar
        active_drivers_found = []
        print("\nProcessing Wikipedia table rows:")
        for idx, row in tqdm(enumerate(rows[1:], 1), total=total_rows, desc="Drivers processed"):
            try:
                # Extract cells from each row
                cells = row.find_elements(By.TAG_NAME, "td")
                
                # Skip rows with too few cells
                if len(cells) < 5:
                    continue
                
                # Extract basic data with safe index handling
                def safe_get_text(cell_list, index):
                    if index >= 0 and index < len(cell_list):
                        text = cell_list[index].text.strip()
                        return "0" if text in ["–", "", "—", "-"] else text
                    return "0"
                
                driver_name = safe_get_text(cells, driver_idx)
                if not driver_name or driver_name == "0":
                    continue
                
                # Clean driver name and check if this is an active driver
                driver_name_clean = clean_text(driver_name)
                
                # Check if this driver is in our active drivers list
                is_active = False
                found_name = ""
                
                # Try different name formats
                driver_lower = driver_name.lower()
                driver_clean_lower = driver_name_clean.lower()
                
                for active_name in active_drivers_list:
                    active_lower = active_name.lower()
                    active_clean = clean_text(active_name).lower()
                    
                    # Special handling for Zhou Guanyu where Wikipedia might have "Guanyu Zhou"
                    if (driver_lower == active_lower or 
                        driver_clean_lower == active_clean or
                        driver_lower in active_lower or 
                        active_lower in driver_lower or
                        (active_name == "Zhou Guanyu" and (
                            driver_lower == "guanyu zhou" or 
                            driver_lower == "zhou guanyu"
                        ))):
                        is_active = True
                        found_name = active_name
                        break
                
                # Skip if not an active driver
                if not is_active:
                    continue
                
                # Log the match
                print(f"✓ Matched active driver: Wiki name '{driver_name}' with list name '{found_name}'")
                active_drivers_found.append(found_name)
                
                # Extract data for this active driver
                nationality = safe_get_text(cells, indices.get("Nationality", -1))
                seasons = safe_get_text(cells, indices.get("Seasons", -1))
                championships = safe_get_text(cells, indices.get("Championships", -1))
                entries = safe_get_text(cells, indices.get("Entries", -1))
                starts = safe_get_text(cells, indices.get("Starts", -1))
                poles = safe_get_text(cells, indices.get("Poles", -1))
                wins = safe_get_text(cells, indices.get("Wins", -1))
                podiums = safe_get_text(cells, indices.get("Podiums", -1))
                fastest_laps = safe_get_text(cells, indices.get("Fastest laps", -1))
                points = safe_get_text(cells, indices.get("Points", -1))
                
                # Get the link to the driver's profile (with error handling)
                try:
                    link_element = cells[driver_idx].find_element(By.TAG_NAME, "a")
                    driver_link = link_element.get_attribute("href")
                except NoSuchElementException:
                    driver_link = ""
                
                # Save data in a dictionary - use the correct name format from the active list
                driver_data = {
                    'Driver name': found_name if found_name else driver_name,
                    'Driver name clean': driver_name_clean,
                    'Nationality': nationality,
                    'Seasons competed': seasons,
                    'Drivers Championships': championships,
                    'Race entries': entries,
                    'Race starts': starts,
                    'Pole positions': poles,
                    'Race wins': wins,
                    'Podiums': podiums,
                    'Fastest laps': fastest_laps,
                    'Points': points,
                    'driver_link': driver_link,
                    'Nombre': found_name if found_name else driver_name,
                    'Nombre_Completo': found_name if found_name else driver_name
                }
                
                drivers_data.append(driver_data)
                
                # Save every 5 drivers
                if len(drivers_data) % 5 == 0:
                    save_wiki_data(drivers_data)
                    save_partial_data(drivers_data, backup_json)
            
            except Exception as e:
                print(f"Error processing row {idx}: {str(e)}")
                continue
        
        # Check if we found all active drivers
        not_found = set(name.lower() for name in active_drivers_list) - set(name.lower() for name in active_drivers_found)
        if not_found:
            print(f"\nWARNING: Could not find {len(not_found)} active drivers in Wikipedia:")
            for name in not_found:
                print(f"  - {name}")
        
        print(f"\nSuccessfully extracted data for {len(drivers_data)} active F1 drivers from Wikipedia")
        return drivers_data
    
    except Exception as e:
        print(f"Error during Wikipedia scraping: {str(e)}")
        return []
    
    finally:
        driver.quit()

# Function to save Wikipedia data
def save_wiki_data(drivers_data):
    try:
        with open(wiki_csv, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=wiki_columns)
            writer.writeheader()
            
            for driver in drivers_data:
                # Create a dictionary with only the wiki-relevant columns
                wiki_data = {col: driver.get(col, '') for col in wiki_columns}
                writer.writerow(wiki_data)
        print(f"Wikipedia data saved to {wiki_csv}")
    except Exception as e:
        print(f"Error saving Wikipedia data: {str(e)}")

# Function to normalize driver name for URL
def normalize_name_for_url(name):
    # Dictionary of special known names  
    special_names = {
        "Lewis Hamilton": "lewis-hamilton",
        "Max Verstappen": "max-verstappen",
        "Charles Leclerc": "charles-leclerc",
        "Fernando Alonso": "fernando-alonso",
        "Lando Norris": "lando-norris",
        "Carlos Sainz": "carlos-sainz",
        "Sergio Pérez": "sergio-perez",
        "Nico Hülkenberg": "nico-hulkenberg",
        "Valtteri Bottas": "valtteri-bottas",
        "Lance Stroll": "lance-stroll",
        "Oscar Piastri": "oscar-piastri",
        "Zhou Guanyu": "zhou-guanyu",
        "Alex Albon": "alex-albon",
        "Alexander Albon": "alex-albon",
        "Kevin Magnussen": "kevin-magnussen",
        "Pierre Gasly": "pierre-gasly",
        "Esteban Ocon": "esteban-ocon",
        "Yuki Tsunoda": "yuki-tsunoda",
        "Logan Sargeant": "logan-sargeant",
        "George Russell": "george-russell",
        "Daniel Ricciardo": "daniel-ricciardo"
    }
    
    # If the name is in our special names dictionary, return that value
    if name in special_names:
        return special_names[name]
    
    # Clean the name
    cleaned_name = clean_text(name)
    
    # Standard normalization
    normalized = cleaned_name.lower().replace(" ", "-")
    normalized = re.sub(r'[^a-z0-9\-]', '', normalized)
    return normalized

# Function to map statistics to columns
def map_stat_to_column(data_dict, stat_title, stat_value):
    stat_title_lower = stat_title.lower()
    
    # First/Last Race
    if "first race" in stat_title_lower:
        data_dict['Primera_Carrera'] = stat_value
    elif "last race" in stat_title_lower:
        data_dict['Última_Carrera'] = stat_value
    
    # Sprint Wins
    elif "sprint win" in stat_title_lower:
        data_dict['Victorias_Sprint'] = stat_value
    
    # DNF/DNS
    elif stat_title_lower == "dnf":
        data_dict['DNF'] = stat_value
    elif stat_title_lower == "dns":
        data_dict['DNS'] = stat_value
    
    # Fastest Laps and Race Laps
    elif "fastest lap" in stat_title_lower:
        data_dict['Vueltas_Rápidas'] = stat_value
    elif "race lap" in stat_title_lower:
        data_dict['Vueltas_Carrera'] = stat_value
    
    # Races Led and Laps Led
    elif "races led" in stat_title_lower:
        data_dict['Carreras_Lideradas'] = stat_value
    elif "laps led" in stat_title_lower:
        data_dict['Vueltas_Lideradas'] = stat_value
    
    # Points
    elif stat_title_lower == "points":
        data_dict['Puntos'] = stat_value
    
    # First/Last Pole
    elif "first pole" in stat_title_lower:
        data_dict['Primera_Pole'] = stat_value
    elif "last pole" in stat_title_lower:
        data_dict['Última_Pole'] = stat_value
    
    # Current Team
    elif "current team" in stat_title_lower:
        data_dict['Equipo_Actual'] = stat_value
    
    # Total Poles and Total Podiums
    elif ("total pole" in stat_title_lower) or (stat_title_lower == "pole positions"):
        data_dict['Total_Poles'] = stat_value
    elif ("total podium" in stat_title_lower) or (stat_title_lower == "podiums"):
        data_dict['Total_Podios'] = stat_value
    
    # First/Last Podium
    elif "first podium" in stat_title_lower:
        data_dict['Primer_Podio'] = stat_value
    elif "last podium" in stat_title_lower:
        data_dict['Último_Podio'] = stat_value
    
    # Podium Rate, Max Season Podiums, Podium Streak
    elif "podium rate" in stat_title_lower or "podium percentage" in stat_title_lower:
        data_dict['Porcentaje_Podios'] = stat_value
    elif "max season podiums" in stat_title_lower or "most podiums in a season" in stat_title_lower:
        data_dict['Máximo_Podios_Temporada'] = stat_value
    elif "podium streak" in stat_title_lower or "longest podium streak" in stat_title_lower:
        data_dict['Racha_Podios'] = stat_value
    
    # First/Last Win
    elif "first win" in stat_title_lower:
        data_dict['Primera_Victoria'] = stat_value
    elif "last win" in stat_title_lower:
        data_dict['Última_Victoria'] = stat_value
    
    # Win Rate, Wins From Pole, Max Season Wins, Win Streak
    elif "win rate" in stat_title_lower or "win percentage" in stat_title_lower:
        data_dict['Porcentaje_Victorias'] = stat_value
    elif "wins from pole" in stat_title_lower:
        data_dict['Victorias_Desde_Pole'] = stat_value
    elif "max season wins" in stat_title_lower or "most wins in a season" in stat_title_lower:
        data_dict['Máximo_Victorias_Temporada'] = stat_value
    elif "win streak" in stat_title_lower or "longest win streak" in stat_title_lower:
        data_dict['Racha_Victorias'] = stat_value
    
    # Wins
    elif stat_title_lower == "wins" or "race wins" in stat_title_lower:
        if 'Race wins' not in data_dict:
            data_dict['Race wins'] = stat_value
    
    # Championships
    elif "championships" in stat_title_lower or "world titles" in stat_title_lower:
        if 'Drivers Championships' not in data_dict:
            data_dict['Drivers Championships'] = stat_value

# Function to extract data from Pitwall
def get_pitwall_data(driver_info):
    driver_name = driver_info['driver_name']
    driver_name_clean = driver_info['driver_name_clean']
    
    try:
        driver = init_driver(headless=True)
        pitwall_data = {'Driver name': driver_name}
        
        # Normalize the name for URL
        normalized_name = normalize_name_for_url(driver_name)
        # Also use the clean name as an alternative
        normalized_clean = driver_name_clean.lower().replace(" ", "-")
        
        # Try with several name variants
        urls_to_try = [f"https://pitwall.app/drivers/{normalized_name}"]
        
        # If the names are different, add the other one
        if normalized_clean != normalized_name:
            urls_to_try.append(f"https://pitwall.app/drivers/{normalized_clean}")
        
        # Add some alternative variants
        name_parts = normalized_name.split("-")
        if len(name_parts) > 1:
            # Only first name and last name
            urls_to_try.append(f"https://pitwall.app/drivers/{name_parts[0]}-{name_parts[-1]}")
            # Only last name
            urls_to_try.append(f"https://pitwall.app/drivers/{name_parts[-1]}")
        
        # Remove duplicates
        urls_to_try = list(dict.fromkeys(urls_to_try))
        
        print(f"Trying to access Pitwall data for {driver_name}")
        print(f"URLs to try: {urls_to_try}")
        
        success = False
        for url in urls_to_try:
            try:
                driver.get(url)
                print(f"Accessing URL: {url}")
                
                # Wait for the page to load
                wait = WebDriverWait(driver, 10)
                try:
                    wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, ".info-pane-stats, .stats-block, .driver-detail-stats")))
                    success = True
                    print(f"Page loaded successfully for {driver_name}")
                    time.sleep(1)
                    break
                except TimeoutException:
                    # Check if there's any content on the page
                    try:
                        if driver.find_element(By.TAG_NAME, "body").text and "404" not in driver.title:
                            success = True
                            print(f"Page contains content for {driver_name}")
                            time.sleep(1)
                            break
                    except:
                        pass
            except Exception as e:
                print(f"Error accessing {url}: {str(e)}")
                continue
        
        if not success:
            print(f"Could not access Pitwall data for {driver_name}")
            return pitwall_data
        
        # Extract full name if available
        try:
            # Try different selectors for the full name
            nombre_elemento = None
            for selector in ["h1.driver-name", "h1", "#info-pane h1"]:
                try:
                    nombre_elemento = driver.find_element(By.CSS_SELECTOR, selector)
                    break
                except NoSuchElementException:
                    continue
            
            if nombre_elemento:
                nombre_completo = nombre_elemento.text.strip()
                pitwall_data['Nombre_Completo'] = nombre_completo
                print(f"Found full name for {driver_name}: {nombre_completo}")
        except NoSuchElementException:
            pitwall_data['Nombre_Completo'] = driver_name
        
        # Extract statistics data from the stats cards
        # Try each of the possible selectors for statistics
        stats_elements = []
        for selector in [".stats-block", ".small-blocks .stats-block", ".driver-detail-stats .stat-card", ".big-blocks .stats-block"]:
            stats_elements = driver.find_elements(By.CSS_SELECTOR, selector)
            if stats_elements:
                print(f"Found {len(stats_elements)} stat elements for {driver_name} using selector: {selector}")
                # Process each statistic found
                for stat in stats_elements:
                    try:
                        # Try different patterns to extract the title and value of the statistic
                        title_element = None
                        value_element = None
                        
                        # Pattern 1: .stat-title and .stat-value
                        try:
                            title_element = stat.find_element(By.CSS_SELECTOR, ".stat-title")
                            value_element = stat.find_element(By.CSS_SELECTOR, ".stat-value")
                        except NoSuchElementException:
                            pass
                        
                        # Pattern 2: .title and .value/.content
                        if not title_element or not value_element:
                            try:
                                title_element = stat.find_element(By.CSS_SELECTOR, ".title")
                                try:
                                    value_element = stat.find_element(By.CSS_SELECTOR, ".value")
                                except:
                                    try:
                                        value_element = stat.find_element(By.CSS_SELECTOR, ".content")
                                    except:
                                        pass
                            except NoSuchElementException:
                                pass
                        
                        # If elements not found, skip to next statistic
                        if not title_element or not value_element:
                            continue
                        
                        stat_title = title_element.text.strip()
                        stat_value = value_element.text.strip()
                        
                        # Sometimes the value contains links, try to get just the text
                        if not stat_value and value_element.find_elements(By.TAG_NAME, "a"):
                            stat_value = value_element.find_element(By.TAG_NAME, "a").text.strip()
                        
                        print(f"Found stat for {driver_name}: {stat_title} = {stat_value}")
                        
                        # Map statistic titles to our columns
                        map_stat_to_column(pitwall_data, stat_title, stat_value)
                    
                    except (NoSuchElementException, StaleElementReferenceException) as e:
                        print(f"Error processing stat for {driver_name}: {str(e)}")
                        continue
        
        return pitwall_data
    
    except Exception as e:
        print(f"Error getting Pitwall data for {driver_name}: {str(e)}")
        return {'Driver name': driver_name}
    
    finally:
        driver.quit()

# Function to process drivers in parallel for Pitwall
def process_pitwall_in_parallel(drivers_data, max_workers=4, batch_size=10):
    pitwall_data_list = []
    total_drivers = len(drivers_data)
    
    # Prepare data for parallel processing
    driver_info_list = [
        {'driver_name': driver['Driver name'], 
         'driver_name_clean': driver.get('Driver name clean', driver['Driver name'])}
        for driver in drivers_data
    ]
    
    # Process in batches to avoid overloading the system
    print(f"\nExtracting Pitwall data for {total_drivers} active drivers:")
    for i in range(0, total_drivers, batch_size):
        batch = driver_info_list[i:i + batch_size]
        
        # Create a progress bar for the current batch
        with tqdm(total=len(batch), desc=f"Batch {i//batch_size + 1}/{(total_drivers + batch_size - 1)//batch_size}") as pbar:
            # Process the batch in parallel
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                # Submit jobs
                future_to_driver = {executor.submit(get_pitwall_data, info): info for info in batch}
                
                # Collect results as they complete
                for future in concurrent.futures.as_completed(future_to_driver):
                    driver_info = future_to_driver[future]
                    try:
                        pitwall_data = future.result()
                        pitwall_data_list.append(pitwall_data)
                        print(f"Completed Pitwall data extraction for {driver_info['driver_name']}")
                    except Exception as exc:
                        print(f"Driver {driver_info['driver_name']} generated an exception: {exc}")
                    finally:
                        pbar.update(1)
        
        # Save partial results after each batch
        if i % (batch_size * 2) == 0 and pitwall_data_list:
            save_pitwall_data(pitwall_data_list)
            save_partial_data(pitwall_data_list, os.path.join(DRIVERS_DIR, 'pitwall_active_backup.json'))
    
    return pitwall_data_list

# Function to save Pitwall data
def save_pitwall_data(pitwall_data_list):
    try:
        with open(pitwall_csv, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=pitwall_columns)
            writer.writeheader()
            
            for driver_data in pitwall_data_list:
                # Create a dictionary with only Pitwall-relevant columns
                pitwall_data = {col: driver_data.get(col, '') for col in pitwall_columns}
                writer.writerow(pitwall_data)
        print(f"Pitwall data saved to {pitwall_csv}")
    except Exception as e:
        print(f"Error saving Pitwall data: {str(e)}")

# Function to save partial data in JSON format
def save_partial_data(data, filename):
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
        print(f"Partial data saved to {filename}")
    except Exception as e:
        print(f"Error saving partial data: {str(e)}")

# Function to combine Wikipedia and Pitwall data
def combine_data(wiki_data, pitwall_data_list):
    # Create a dictionary to quickly lookup Pitwall data by driver name
    pitwall_dict = {item['Driver name']: item for item in pitwall_data_list}
    
    # Combine the data
    combined_data = []
    for driver in wiki_data:
        driver_name = driver['Driver name']
        pitwall_item = pitwall_dict.get(driver_name, {})
        
        # Combine the data
        combined_data_item = {**driver}
        for key, value in pitwall_item.items():
            if key in combined_columns:
                combined_data_item[key] = value
        
        # Remove keys we don't need
        if 'driver_link' in combined_data_item:
            del combined_data_item['driver_link']
        if 'Driver name clean' in combined_data_item:
            del combined_data_item['Driver name clean']
        
        combined_data.append(combined_data_item)
    
    return combined_data

# Function to save combined data
def save_combined_data(combined_data):
    try:
        with open(combined_csv, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=combined_columns)
            writer.writeheader()
            
            for driver_data in combined_data:
                # Create a dictionary with only relevant columns
                combined_row = {col: driver_data.get(col, '') for col in combined_columns}
                writer.writerow(combined_row)
        print(f"Combined data saved to {combined_csv}")
    except Exception as e:
        print(f"Error saving combined data: {str(e)}")

# =============================================
# Part 2: Data Cleaning Functions
# =============================================

# Función para limpiar caracteres especiales
def limpiar_nombre(nombre):
    if pd.isna(nombre) or nombre == '':
        return ''
    
    # Convertir a string para asegurar que podamos procesarlo
    nombre = str(nombre)
    
    # Mantener solo letras, números y espacios
    nombre_limpio = re.sub(r'[^a-zA-Z0-9\s]', '', nombre)
    
    # Eliminar espacios múltiples
    nombre_limpio = re.sub(r'\s+', ' ', nombre_limpio).strip()
    
    return nombre_limpio

# Función para seleccionar el valor no nulo o el mayor entre columnas duplicadas
def seleccionar_mejor_valor(row, col1, col2):
    # Si ambos valores son numéricos, seleccionar el mayor
    try:
        val1 = float(row[col1]) if not pd.isna(row[col1]) else 0
        val2 = float(row[col2]) if not pd.isna(row[col2]) else 0
        return max(val1, val2)
    except:
        # Si no son numéricos, devolver el que no sea nulo o vacío
        if pd.isna(row[col1]) or row[col1] == '':
            return row[col2]
        return row[col1]

# Función para extraer campeonatos mejorado
def extraer_campeonatos_mejorado(valor):
    # Si el valor es nulo, retornar 0 para cantidad y cadena vacía para años
    if pd.isna(valor) or valor == '' or valor == 0 or valor == '0':
        return 0, ''
    
    # Convertir a string para asegurar que podamos procesarlo
    valor = str(valor)
    
    # Para valores como "2\n2005–2006" donde el primer número es la cantidad
    if '\n' in valor:
        partes = valor.split('\n')
        try:
            num_campeonatos = int(partes[0])
            años = partes[1] if len(partes) > 1 else ''
            return num_campeonatos, años
        except ValueError:
            pass  # Si no se puede convertir, continuamos con otros métodos
    
    # Para casos como "2005–2006" donde solo hay años sin número explícito
    # Contamos los años o rangos separados por comas
    try:
        # Si solo hay años (2005-2006, 2007), contamos cuántos años o rangos hay
        años_match = re.findall(r'(\d{4}(?:-\d{4})?)', valor)
        if años_match:
            # Contar rangos y años individuales
            num_campeonatos = len(años_match)
            return num_campeonatos, valor
    except:
        pass
    
    # Casos donde el formato es diferente
    try:
        # Buscar cualquier número en el string
        import re
        match = re.search(r'(\d+)', valor)
        if match:
            num_campeonatos = int(match.group(1))
            # Si el número está al principio, asumimos que es la cantidad
            if valor.startswith(match.group(0)):
                años = valor[len(match.group(0)):].strip()
            else:
                años = valor
            return num_campeonatos, años
    except:
        pass
    
    # Si llegamos aquí, simplemente asumimos que el texto completo son años
    # y que el número de campeonatos es la cantidad de años/rangos separados por comas
    try:
        partes = valor.split(',')
        return len(partes), valor
    except:
        return 1, valor  # Default: asumimos 1 campeonato

# Función para convertir porcentaje en formato texto a decimal
def convertir_porcentaje_a_decimal(valor):
    if pd.isna(valor) or valor == '' or valor == 0:
        return 0.0
    
    try:
        # Convertir a string y eliminar espacios
        valor = str(valor).strip()
        
        # Si ya es un número sin símbolo %, simplemente convertir
        if valor.replace('.', '').replace(',', '').isdigit():
            # Manejar comas decimales (formato europeo)
            valor = valor.replace(',', '.')
            return float(valor) / 100.0
        
        # Si tiene formato de porcentaje (por ejemplo "25.5%")
        if '%' in valor:
            # Quitar el símbolo '%' y convertir a float
            valor = valor.replace('%', '').strip()
            # Manejar comas decimales
            valor = valor.replace(',', '.')
            return float(valor) / 100.0
        
        # Caso especial para valores como "25.5 %"
        if ' ' in valor and '%' in valor:
            valor = valor.replace('%', '').replace(' ', '')
            valor = valor.replace(',', '.')
            return float(valor) / 100.0
    except:
        # Si hay error, intentar extraer números con regex
        import re
        match = re.search(r'(\d+[.,]?\d*)', valor)
        if match:
            num = match.group(1).replace(',', '.')
            return float(num) / 100.0
    
    # Si no se pudo convertir, retornar 0
    return 0.0

# Función para contar temporadas
def count_seasons(seasons_str):
    """
    Cuenta temporadas en cadenas como:
      - "1991–2006"         → rango inclusivo
      - "1991-2006, 2010"   → varios rangos o años sueltos
    """
    if pd.isna(seasons_str):
        return 0

    total = 0
    # Dividir por comas (y posibles espacios)
    segmentos = re.split(r',\s*', seasons_str)
    for seg in segmentos:
        seg = seg.strip()
        # Detectar guión largo (–) o normal (-)
        if '–' in seg:
            start, end = seg.split('–')
        elif '-' in seg:
            start, end = seg.split('-')
        else:
            # Un año suelto
            total += 1
            continue

        # Sumar rango inclusivo
        try:
            total += int(end) - int(start) + 1
        except ValueError:
            # Si hay algo raro, puedes omitirlo o manejarlo aparte
            pass

    return total

# Función para limpiar y procesar todo el dataset
def clean_dataset():
    try:
        # Leer el archivo combinado
        df_pilotos_tarjetas = pd.read_csv(combined_csv)
        
        # Limpiar nombres de pilotos
        if 'Driver name' in df_pilotos_tarjetas.columns:
            df_pilotos_tarjetas['Driver name'] = df_pilotos_tarjetas['Driver name'].apply(limpiar_nombre)
        
        # Eliminar columnas redundantes
        try:
            df_pilotos_tarjetas.drop(columns=["Nombre_Completo", "Nombre"], inplace=True)
            df_pilotos_tarjetas.fillna(0, inplace=True)
        except KeyError as e:
            print(f"Advertencia: {e}. Algunas columnas no existen en el DataFrame.")
        
        # Columnas duplicadas que necesitan ser consolidadas
        columnas_duplicadas = {
            'Points': 'Puntos',               # Points y Puntos parecen ser lo mismo
            'Podiums': 'Total_Podios',        # Ambas columnas contienen información de podios
            'Pole positions': 'Total_Poles',  # Ambas columnas contienen información de poles
            'Fastest laps': 'Vueltas_Rápidas' # Contienen la misma información
        }
        
        # Consolidar columnas duplicadas
        for col_original, col_duplicada in columnas_duplicadas.items():
            if col_original in df_pilotos_tarjetas.columns and col_duplicada in df_pilotos_tarjetas.columns:
                # Crear nombre para la columna consolidada
                col_consolidada = col_duplicada  # Usamos el nombre en español
                
                # Crear la columna consolidada
                df_pilotos_tarjetas[col_consolidada] = df_pilotos_tarjetas.apply(
                    lambda row: seleccionar_mejor_valor(row, col_original, col_duplicada), 
                    axis=1
                )
                
                # Eliminar la columna original
                if col_original != col_duplicada:
                    df_pilotos_tarjetas.drop(columns=[col_original], inplace=True)
        
        # Columnas numéricas que necesitan ser convertidas
        columnas_numericas = ['Total_Poles', 'Total_Podios', 'Victorias_Sprint',
            'DNF', 'DNS', 'Vueltas_Rápidas', 'Vueltas_Carrera',
            'Carreras_Lideradas', 'Vueltas_Lideradas', 'Puntos',
            'Máximo_Podios_Temporada', 'Racha_Podios',
            'Victorias_Desde_Pole', 'Máximo_Victorias_Temporada', 'Racha_Victorias',
            'Race entries', 'Race starts'
        ]
        
        # Convertir a tipo numérico
        for col in columnas_numericas:
            if col in df_pilotos_tarjetas.columns:
                df_pilotos_tarjetas[col] = pd.to_numeric(df_pilotos_tarjetas[col], errors='coerce').fillna(0)
        
        # Procesar los campeonatos (extraer número de campeonatos)
        campeonatos_extraidos = df_pilotos_tarjetas['Drivers Championships'].apply(extraer_campeonatos_mejorado)
        df_pilotos_tarjetas['Num_Campeonatos'] = [x[0] for x in campeonatos_extraidos]
        df_pilotos_tarjetas.drop(columns=['Drivers Championships'], inplace=True)
        
        # Convertir porcentajes a decimal
        columnas_porcentaje = ['Porcentaje_Podios', 'Porcentaje_Victorias']
        
        for columna in columnas_porcentaje:
            if columna in df_pilotos_tarjetas.columns:
                # Crear una columna temporal
                temp_col_name = f"{columna}_temp"
                df_pilotos_tarjetas[temp_col_name] = df_pilotos_tarjetas[columna].apply(convertir_porcentaje_a_decimal)
                
                # Eliminar la columna original
                df_pilotos_tarjetas.drop(columns=[columna], inplace=True)
                
                # Renombrar la columna temporal al nombre original
                df_pilotos_tarjetas.rename(columns={temp_col_name: columna}, inplace=True)
        
        # Procesar la columna "Race wins" para mantener solo el número antes de "/"
        if 'Race wins' in df_pilotos_tarjetas.columns:
            df_pilotos_tarjetas["Race wins"] = (
                df_pilotos_tarjetas["Race wins"]
                    .astype(str)           # por si viene como objeto mixto
                    .str.split("/")        # divide en dos partes máximo
                    .str[0]                # toma la primera (antes del '/')
                    .astype(int)           # pasa a int
                    .fillna(0)             # opcional: nulos → 0
            )
        
        # Convertir todas las columnas tipo object a string
        columnas_object = df_pilotos_tarjetas.select_dtypes(include=['object']).columns.tolist()
        for columna in columnas_object:
            df_pilotos_tarjetas[columna] = df_pilotos_tarjetas[columna].astype('string')
        
        # Contar el número de temporadas
        df_pilotos_tarjetas['Num_seasons'] = df_pilotos_tarjetas['Seasons competed'].apply(count_seasons)
        
        # Guardar el dataset final limpio
        df_pilotos_tarjetas.to_csv(final_dataset_csv, index=False)
        print(f"Dataset limpio guardado en {final_dataset_csv}")
        
        return df_pilotos_tarjetas
    
    except Exception as e:
        print(f"Error al limpiar el dataset: {str(e)}")
        return None

# Función para eliminar archivos temporales
def clean_temp_files():
    """Elimina archivos temporales generados durante el proceso"""
    files_to_remove = [
        wiki_csv,
        pitwall_csv,
        combined_csv,
        backup_json,
        'pitwall_active_backup.json',
        'active_drivers_list.json'
    ]
    
    for file in files_to_remove:
        try:
            if os.path.exists(file):
                os.remove(file)
                print(f"Archivo temporal eliminado: {file}")
        except Exception as e:
            print(f"No se pudo eliminar {file}: {str(e)}")

# =============================================
# Main Function
# =============================================

def main():
    """Función principal que coordina todo el proceso"""
    print("Iniciando proceso completo de scraping y limpieza de datos de pilotos de F1 activos...")
    
    try:
        # 0. Forzar la actualización de la lista de pilotos activos
        print("Actualizando lista de pilotos activos desde Pitwall...")
        active_drivers = fetch_active_drivers(save_to_file=True)
        
        print(f"Pilotos activos para procesar: {active_drivers}")
        
        # 2. Obtener datos de Wikipedia para pilotos activos
        wiki_drivers = get_wikipedia_drivers(active_drivers)
        
        # Verificar si encontramos suficientes pilotos
        if len(wiki_drivers) == 0:
            print("No se encontraron pilotos activos en Wikipedia. Verifique la lista de pilotos activos o la estructura del sitio web.")
            return
        
        # 3. Guardar datos de Wikipedia
        save_wiki_data(wiki_drivers)
        print(f"Datos de Wikipedia para {len(wiki_drivers)} pilotos activos guardados")
        
        # 4. Procesar datos de Pitwall en paralelo con barra de progreso
        pitwall_data_list = process_pitwall_in_parallel(wiki_drivers)
        
        # 5. Guardar datos de Pitwall
        save_pitwall_data(pitwall_data_list)
        print(f"Datos de Pitwall para {len(pitwall_data_list)} pilotos activos guardados")
        
        # 6. Combinar datos de manera eficiente
        combined_data = combine_data(wiki_drivers, pitwall_data_list)
        
        # 7. Guardar datos combinados
        save_combined_data(combined_data)
        print(f"Datos combinados guardados en {combined_csv}")
        
        # 8. Limpiar el dataset
        print("\nIniciando proceso de limpieza del dataset...")
        clean_dataset()
        
        # 9. Eliminar archivos temporales
        print("\nEliminando archivos temporales...")
        clean_temp_files()
        
        print("\n¡Proceso completo finalizado exitosamente!")
        print(f"Dataset final disponible en: {final_dataset_csv}")
        print(f"Se procesaron {len(wiki_drivers)} pilotos de F1 activos en total.")
        
    except KeyboardInterrupt:
        print("\nProceso interrumpido por el usuario. Guardando datos parciales...")
        # Guardar datos parciales en caso de interrupción
        if 'wiki_drivers' in locals() and wiki_drivers:
            save_wiki_data(wiki_drivers)
        if 'pitwall_data_list' in locals() and pitwall_data_list:
            save_pitwall_data(pitwall_data_list)
        if 'combined_data' in locals() and combined_data:
            save_combined_data(combined_data)
        print("Datos parciales guardados.")
    
    except Exception as e:
        print(f"Error en el proceso principal: {str(e)}")

if __name__ == "__main__":
    main()