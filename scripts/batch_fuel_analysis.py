import pandas as pd
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1. CONFIGURATION AND CONSTANTS ---
INPUT_DIR = '../obdiidata/' # Directory containing all your CSV files
OUTPUT_LOG_FILE = '../analysis/batch_analysis_log_relative.csv'
CAR_MODEL = 'Toyota Etios (Baseline)'

# --- Environmental Benchmarks (Constants)
LITER_TO_KG_CO2 = 2.3
KG_CO2_PER_TREE_YEAR = 22

# --- Thresholds (Tunable Parameters)
RPM_THRESHOLD_IDLE = 500
SPEED_THRESHOLD = 1.0
RICH_THRESHOLD = 0.95
HARD_ACCEL_THRESHOLD = 8.0  # km/h per second
HARD_BRAKE_THRESHOLD = -10.0 # km/h per second
LUGGING_RPM_MAX = 1500
LUGGING_LOAD_MIN = 70.0
LUGGING_SPEED_MIN = 10.0
LUGGING_THROTTLE_MIN = 30.0

# --- Raw Cost Weights (Used for simple summation to establish baseline) ---
W_RAW_IDLING = 1.0
W_RAW_RICH_MIXTURE = 1.0
W_RAW_HARD_EVENT = 1.0
W_RAW_LUGGING = 1.0


def classify_drive_state(row):
    """Helper function for Drive State Segmentation."""
    speed = row['VEHICLE_SPEED ()']
    rpm = row['ENGINE_RPM ()']
    if speed > SPEED_THRESHOLD:
        return 'Driving'
    elif speed <= SPEED_THRESHOLD and rpm > RPM_THRESHOLD_IDLE:
        return 'Idling (Engine On)'
    else:
        return 'Stopped/Off'


def analyze_single_trip(file_path: str) -> dict:
    """Processes a single OBD data file and returns all calculated metrics."""
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        return {'Trip_Name': os.path.basename(file_path), 'Status': f'ERROR: {e}'}

    df.sort_values(by='ENGINE_RUN_TINE ()', inplace=True)
    df.reset_index(drop=True, inplace=True)
    total_records = len(df)
    
    if total_records < 2:
        return {'Trip_Name': os.path.basename(file_path), 'Status': 'ERROR: Too few records'}

    df['ENGINE_RUN_TINE ()'] = df['ENGINE_RUN_TINE ()'] - df['ENGINE_RUN_TINE ()'].iloc[0]

    # --- 3. FEATURE ENGINEERING & SEGMENTATION ---
    
    df['Drive_State'] = df.apply(classify_drive_state, axis=1)
    state_percentages = (df['Drive_State'].value_counts() / total_records) * 100
    idling_percentage = state_percentages.get('Idling (Engine On)', 0.0)
    driving_records = df['Drive_State'].value_counts().get('Driving', 1)

    # B. Hard Events (Acceleration/Braking)
    df['Delta_T'] = df['ENGINE_RUN_TINE ()'].diff().fillna(df['ENGINE_RUN_TINE ()'].iloc[1] - df['ENGINE_RUN_TINE ()'].iloc[0])
    df['Delta_V'] = df['VEHICLE_SPEED ()'].diff().fillna(0)
    df['Acceleration'] = df['Delta_V'] / df['Delta_T']
    
    df['Event_Type'] = 'None'
    df.loc[df['Acceleration'] >= HARD_ACCEL_THRESHOLD, 'Event_Type'] = 'Hard Acceleration'
    df.loc[df['Acceleration'] <= HARD_BRAKE_THRESHOLD, 'Event_Type'] = 'Hard Braking'
    event_counts = df['Event_Type'].value_counts()
    
    hard_brake_count = event_counts.get('Hard Braking', 0)
    hard_accel_count = event_counts.get('Hard Acceleration', 0)
    normalized_brakes = hard_brake_count / driving_records * 1000
    normalized_accels = hard_accel_count / driving_records * 1000

    # C. Rich Mixture (Emissions Proxy)
    df['Rich_Mixture'] = df['FUEL_AIR_COMMANDED_EQUIV_RATIO ()'] < RICH_THRESHOLD
    rich_percentage = (df['Rich_Mixture'].sum() / total_records) * 100

    # D. Lugging Detection (Refined Logic)
    df['Is_Lugging'] = (
        (df['ENGINE_RPM ()'] < LUGGING_RPM_MAX) &
        (df['ENGINE_LOAD ()'] > LUGGING_LOAD_MIN) &
        (df['VEHICLE_SPEED ()'] > LUGGING_SPEED_MIN) &
        (df['THROTTLE ()'] > LUGGING_THROTTLE_MIN)
    )
    lugging_count = df['Is_Lugging'].sum()
    normalized_lugging = lugging_count / driving_records * 1000

    # --- 4. RAW COST CALCULATION (Used for Relative Scoring) ---
    raw_cost = (
        (idling_percentage * W_RAW_IDLING) + 
        (rich_percentage * W_RAW_RICH_MIXTURE) + 
        (normalized_brakes * W_RAW_HARD_EVENT) + 
        (normalized_accels * W_RAW_HARD_EVENT) +
        (normalized_lugging * W_RAW_LUGGING)
    )

    # --- 5. ENVIRONMENTAL CALCULATION ---
    total_distance_km = df['VEHICLE_SPEED ()'].sum() * df['Delta_T'].mean() / 3600
    estimated_liters_consumed = total_distance_km / 15.0
    estimated_co2_kg = estimated_liters_consumed * LITER_TO_KG_CO2
    years_to_offset = estimated_co2_kg / KG_CO2_PER_TREE_YEAR

    liters_per_km = (estimated_liters_consumed / total_distance_km) if total_distance_km > 0 else 0.0

    # --- 6. Return Results Dictionary ---
    return {
        'Trip_Name': os.path.basename(file_path),
        'Status': 'SUCCESS',
        'Duration_s': df['ENGINE_RUN_TINE ()'].max(),
        'Distance_km': total_distance_km,
        'Fuel_Liters': estimated_liters_consumed,
        'L_per_KM': liters_per_km,
        'CO2_kg': estimated_co2_kg,
        'Trees_Years': years_to_offset,
        'Raw_Cost': raw_cost,
        'P_Idling': idling_percentage,
        'P_RichMix': rich_percentage,
        'N_Lugging': lugging_count,
        'N_HardBrakes': hard_brake_count,
        'N_HardAccels': hard_accel_count,
    }

def run_batch_analysis(directory: str):
    """Iterates through all files, analyzes, logs, and creates a summary."""
    all_files = glob.glob(os.path.join(directory, '*.csv'))
    print(f"Found {len(all_files)} files in {directory}. Starting batch analysis...")
    
    results = []
    for i, file_path in enumerate(all_files):
        print(f"[{i+1}/{len(all_files)}] Analyzing: {os.path.basename(file_path)}")
        result = analyze_single_trip(file_path)
        results.append(result)
    
    log_df = pd.DataFrame(results)
    successful_trips = log_df[log_df['Status'] == 'SUCCESS'].copy()
    
    if successful_trips.empty:
        print("\nFATAL: No successful trips to summarize.")
        return

    # --- BASELINE Z-SCORE CALCULATION ---
    raw_costs = successful_trips['Raw_Cost']
    cost_mean = raw_costs.mean()
    cost_std = raw_costs.std()
    
    # Calculate Z-Score (lower cost = better)
    successful_trips['Z_Score'] = (raw_costs - cost_mean) / cost_std
    
    # Convert Z-Score to 0-100 Scaled Score (0 = Bad, 100 = Good)
    # 0 = 2 sigma worse (Z=2), 50 = Average (Z=0), 100 = 2 sigma better (Z=-2)
    successful_trips['Final_Score'] = np.clip(50 - (successful_trips['Z_Score'] * 25), 0, 100)
    
    # Integrate the new score back into the main log
    log_df = log_df.merge(successful_trips[['Trip_Name', 'Z_Score', 'Final_Score']], on='Trip_Name', how='left')
    log_df.to_csv(OUTPUT_LOG_FILE, index=False)
    
    print(f"\n--- Batch Analysis Complete. ---")
    print(f"Individual trip results logged to {OUTPUT_LOG_FILE}")
    
    # --- Final Analytics for the Batch ---
    
    print("\n=======================================================")
    print(f"       BATCH SUMMARY REPORT ({CAR_MODEL})")
    print("=======================================================")
    print(f"Total Trips Analyzed: {len(all_files)}")
    print(f"Successful Trips: {len(successful_trips)}")
    
    # Aggregated Metrics
    total_km = successful_trips['Distance_km'].sum()
    total_liters = successful_trips['Fuel_Liters'].sum()
    
    print("\n--- Aggregate Trip Totals ---")
    print(f"Total Distance Driven: {total_km:.2f} km")
    print(f"Total Fuel Consumed: {total_liters:.2f} liters")
    print(f"Average Fuel Economy (Calculated): {(total_km / total_liters):.2f} km/L")
    
    # Average Scores and Penalties
    avg_score = successful_trips['Final_Score'].mean()
    avg_idling = successful_trips['P_Idling'].mean()
    
    # Lugging rate per 100km
    total_driving_km = successful_trips[successful_trips['Distance_km'] > 0]['Distance_km'].sum()
    total_lugging_counts = successful_trips['N_Lugging'].sum()
    avg_lugging_rate = (total_lugging_counts / total_driving_km * 100) if total_driving_km > 0 else 0
    
    print("\n--- Performance Averages (Per Trip) ---")
    print(f"Average Relative Score: {avg_score:.1f}/100 (Baseline)")
    print(f"Avg. Time Idling: {avg_idling:.1f}%")
    print(f"Avg. Lugging Rate: {avg_lugging_rate:.2f} Lugging Events per 100km")
    print(f"Avg. Hard Brake Events: {successful_trips['N_HardBrakes'].mean():.1f}")

    # Visualize Score Distribution
    plt.figure(figsize=(8, 6))
    sns.histplot(successful_trips['Final_Score'], bins=10, kde=True, edgecolor='black')
    plt.axvline(avg_score, color='red', linestyle='dashed', linewidth=1, label=f'Batch Average: {avg_score:.1f}')
    plt.title('Distribution of Trip Efficiency Scores (Relative to Batch)', fontsize=16)
    plt.xlabel('Final Efficiency Score (0-100)')
    plt.ylabel('Number of Trips')
    plt.legend()
    plt.show()

    print("=======================================================")


if __name__ == "__main__":
    run_batch_analysis(INPUT_DIR)