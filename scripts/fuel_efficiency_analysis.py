import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --- 1. CONFIGURATION AND CONSTANTS ---
INPUT_FILE = '../obdiidata/drive2.csv'
MAX_ROWS = None
CAR_MODEL = 'Toyota Etios (Proxy)'

# Environmental Benchmarks
LITER_TO_KG_CO2 = 2.3
KG_CO2_PER_TREE_YEAR = 22

# Drive State Thresholds
RPM_THRESHOLD_IDLE = 500
SPEED_THRESHOLD = 1.0

# Emissions Thresholds
RICH_THRESHOLD = 0.95
HARD_ACCEL_THRESHOLD = 8.0 # km/h per second
HARD_BRAKE_THRESHOLD = -10.0 # km/h per second

# NEW LUGGING THRESHOLDS (Refined)
LUGGING_RPM_MAX = 1500     # Lowered to capture genuine struggle
LUGGING_LOAD_MIN = 70.0    # Increased to capture significant engine strain
LUGGING_SPEED_MIN = 10.0
LUGGING_THROTTLE_MIN = 30.0 # Must be requesting power (not just idling load)

# Scoring Weights (Tuned for impact)
W_IDLING = 1.0
W_RICH_MIXTURE = 2.5
W_BRAKE_NORM = 0.6
W_ACCEL_NORM = 0.4
W_LUGGING_PENALTY = 0.02


# --- 2. DATA LOADING AND PREPARATION ---

if not os.path.exists(INPUT_FILE):
    print(f"Error: Input file not found at {INPUT_FILE}")
    exit()

df = pd.read_csv(INPUT_FILE)
df.sort_values(by='ENGINE_RUN_TINE ()', inplace=True)
if MAX_ROWS is not None:
    df = df.head(MAX_ROWS)
total_records = len(df)
df['ENGINE_RUN_TINE ()'] = df['ENGINE_RUN_TINE ()'] - df['ENGINE_RUN_TINE ()'].iloc[0]


# --- 3. FEATURE ENGINEERING & SEGMENTATION ---

# A. Drive State Segmentation (for Idling)
def classify_drive_state(row):
    speed = row['VEHICLE_SPEED ()']
    rpm = row['ENGINE_RPM ()']
    if speed > SPEED_THRESHOLD:
        return 'Driving'
    elif speed <= SPEED_THRESHOLD and rpm > RPM_THRESHOLD_IDLE:
        return 'Idling (Engine On)'
    else:
        return 'Stopped/Off'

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

# D. NEW: Lugging Detection
df['Is_Lugging'] = (
    (df['ENGINE_RPM ()'] < LUGGING_RPM_MAX) &
    (df['ENGINE_LOAD ()'] > LUGGING_LOAD_MIN) &
    (df['VEHICLE_SPEED ()'] > LUGGING_SPEED_MIN) &
    (df['THROTTLE ()'] > LUGGING_THROTTLE_MIN) # Added Throttle filter
)
lugging_count = df['Is_Lugging'].sum()
normalized_lugging = lugging_count / driving_records * 1000


# --- 4. SCORING AND ENVIRONMENTAL CALCULATION ---

# 1. Base Score (Idling Penalty)
base_score = 100.0 - (idling_percentage * W_IDLING)

# 2. Emissions Penalty (Rich Mixture is the primary emissions factor)
emissions_proxy_penalty = rich_percentage * W_RICH_MIXTURE

# 3. Hard Event Penalty
hard_event_penalty = (normalized_brakes * W_BRAKE_NORM) + (normalized_accels * W_ACCEL_NORM)

# 4. NEW: Lugging Penalty
lugging_penalty = normalized_lugging * W_LUGGING_PENALTY

# FINAL SCORE
drive_efficiency_score = max(0, base_score - emissions_proxy_penalty - hard_event_penalty - lugging_penalty)

# ENVIRONMENTAL OUTPUT (Estimation)
total_distance_km = df['VEHICLE_SPEED ()'].sum() * df['Delta_T'].mean() / 3600
estimated_liters_consumed = total_distance_km / 15.0
estimated_co2_kg = estimated_liters_consumed * LITER_TO_KG_CO2
years_to_offset = estimated_co2_kg / KG_CO2_PER_TREE_YEAR


# --- 5. VISUALIZATION AND REPORTING ---

sns.set_style("whitegrid")
plt.figure(figsize=(18, 12))
plt.suptitle(f'Driver Efficiency & Emissions Report for {CAR_MODEL}', fontsize=20, fontweight='bold')

# Subplot 1: Efficiency Score Gauge
plt.subplot(2, 3, 1)
plt.barh(['Efficiency'], [drive_efficiency_score], color='lightgreen')
plt.xlim(0, 100)
plt.title(f'FINAL EFFICIENCY SCORE: {drive_efficiency_score:.1f}/100', fontsize=16)
plt.text(5, 0, f"Total Penalty: {(100 - drive_efficiency_score):.1f} | Lugging: {lugging_penalty:.1f}", color='black', fontsize=10)
plt.tight_layout()

# Subplot 2: Drive State Distribution (Pie Chart)
plt.subplot(2, 3, 2)
plt.pie(state_percentages, labels=state_percentages.index, autopct='%1.1f%%', startangle=90, colors=sns.color_palette('Set2'))
plt.title('Time Distribution of Drive States', fontsize=16)
plt.axis('equal')

# Subplot 3: Hard Events Summary (Bar Chart - FIX APPLIED)
plt.subplot(2, 3, 3)
events_to_plot = event_counts.drop('None', errors='ignore')
# Ensure both categories exist for the palette mapping
if 'Hard Acceleration' not in events_to_plot.index: events_to_plot['Hard Acceleration'] = 0
if 'Hard Braking' not in events_to_plot.index: events_to_plot['Hard Braking'] = 0
events_to_plot = events_to_plot[events_to_plot > 0] # Filter out the zeros now
custom_palette = {'Hard Braking': 'red', 'Hard Acceleration': 'green'}
sns.barplot(
    x=events_to_plot.index, y=events_to_plot.values, 
    hue=events_to_plot.index, palette=custom_palette, legend=False
)
plt.title('Hard Driving Event Counts', fontsize=16)
plt.ylabel('Count')

# Subplot 4: Time-Series of Hard Events on Speed Profile
plt.subplot(2, 1, 2)
plt.plot(df['ENGINE_RUN_TINE ()'], df['VEHICLE_SPEED ()'], color='tab:blue', label='Vehicle Speed', alpha=0.6)
events_df = df[df['Event_Type'] != 'None']
accel_events = events_df[events_df['Event_Type'] == 'Hard Acceleration']
brake_events = events_df[events_df['Event_Type'] == 'Hard Braking']
lugging_events = df[df['Is_Lugging']]

plt.scatter(accel_events['ENGINE_RUN_TINE ()'], accel_events['VEHICLE_SPEED ()'], color='tab:green', s=100, label='Hard Acceleration', marker='^', zorder=5)
plt.scatter(brake_events['ENGINE_RUN_TINE ()'], brake_events['VEHICLE_SPEED ()'], color='tab:red', s=100, label='Hard Braking', marker='v', zorder=5)
# NEW: Overlay Lugging Events
plt.scatter(lugging_events['ENGINE_RUN_TINE ()'], lugging_events['VEHICLE_SPEED ()'], color='tab:orange', s=50, label='Lugging Event', marker='*', zorder=4)

plt.title('Vehicle Speed Profile with Hard Driving & Lugging Events Highlighted', fontsize=16)
plt.xlabel('Engine Run Time (seconds)')
plt.ylabel('Vehicle Speed (km/h)')
plt.legend()


# --- Print Final Environmental Metric ---
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

print("\n=======================================================")
print("             ENVIRONMENTAL IMPACT REPORT               ")
print("=======================================================")
print(f"CAR MODEL: {CAR_MODEL}")
print(f"TRIP DURATION: {df['ENGINE_RUN_TINE ()'].max():.0f} seconds")
print(f"ESTIMATED DISTANCE: {total_distance_km:.2f} km")
print(f"ESTIMATED FUEL USED: {estimated_liters_consumed:.2f} liters")
print(f"ESTIMATED CO2 EMITTED: {estimated_co2_kg:.2f} kg")
print("-------------------------------------------------------")
print(f"LUGGING OCCURRENCES: {lugging_count} records (Penalty: {lugging_penalty:.2f})")
print(f"RICH MIXTURE TIME: {rich_percentage:.2f}% of the drive (Penalty: {emissions_proxy_penalty:.2f})")
print("-------------------------------------------------------")
print(f"TREES TO OFFSET: This trip generated a CO2 burden equivalent to")
print(f"the amount absorbed by one mature tree over {years_to_offset:.2f} years.")
print("=======================================================")