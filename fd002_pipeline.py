#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun  8 15:00:15 2026

@author: cristianabosca
"""


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# =============================================================================
# USER SETTINGS
# =============================================================================
DIR_PATH = '/Users/cristianabosca/Documents/Master Thesis/archive/'  

DATASET_NAME = 'FD002'
WINDOW_SIZE = 10
BASELINE_CYCLES = 5
RUL_CAP = None
VALIDATION_SIZE = 0.20
RANDOM_STATE = 42

# Keep operational settings as model inputs.
USE_SETTINGS_AS_FEATURES = True

# =============================================================================
# COLUMN NAMES
# =============================================================================
index_names = ['unit_nr', 'time_cycles']
setting_names = ['setting_1', 'setting_2', 'setting_3']
sensor_names = [f's_{i}' for i in range(1, 22)]
col_names = index_names + setting_names + sensor_names

# =============================================================================
# LOAD DATA
# =============================================================================
train = pd.read_csv(
    DIR_PATH + f'train_{DATASET_NAME}.txt',
    sep=r'\s+',
    header=None,
    names=col_names
)

test = pd.read_csv(
    DIR_PATH + f'test_{DATASET_NAME}.txt',
    sep=r'\s+',
    header=None,
    names=col_names
)

y_test_file = pd.read_csv(
    DIR_PATH + f'RUL_{DATASET_NAME}.txt',
    sep=r'\s+',
    header=None,
    names=['RUL']
)

print("Train shape:", train.shape)
print("Test shape:", test.shape)
print("y_test shape:", y_test_file.shape)

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
def add_remaining_useful_life(df):
    """
    Build the true RUL for training trajectories.
    """
    max_cycle = df.groupby('unit_nr')['time_cycles'].max().rename('max_cycle')
    out = df.merge(max_cycle, left_on='unit_nr', right_index=True)
    out['RUL'] = out['max_cycle'] - out['time_cycles']
    out = out.drop(columns=['max_cycle'])
    return out


def rolling_slope(values):
    """
    Slope of a sensor over one rolling window.
    A positive or negative slope can carry useful degradation information.
    """
    if np.isnan(values).any():
        return np.nan

    x = np.arange(len(values))
    slope = np.polyfit(x, values, 1)[0]
    return slope


def add_engineered_features(df, sensor_cols, window_size, baseline_cycles):
    """
    Add richer condition indicators:
    - current value
    - rolling mean
    - rolling std
    - rolling min / max
    - 1-step delta
    - delta from early-life baseline
    - exponentially weighted moving average
    - rolling slope
    """
    df = df.copy()

    # Early-life baseline for each engine
    baseline = (
        df[df['time_cycles'] <= baseline_cycles]
        .groupby('unit_nr')[sensor_cols]
        .mean()
        .add_suffix('_baseline')
    )

    df = df.merge(baseline, left_on='unit_nr', right_index=True, how='left')

    grouped = df.groupby('unit_nr')
    feature_blocks = []

    for sensor in sensor_cols:
        g = grouped[sensor]

        feature_block = pd.DataFrame({
            f'{sensor}_raw': df[sensor],
            f'{sensor}_mean_{window_size}': g.transform(
                lambda x: x.rolling(window=window_size, min_periods=window_size).mean()
            ),
            f'{sensor}_std_{window_size}': g.transform(
                lambda x: x.rolling(window=window_size, min_periods=window_size).std()
            ),
            f'{sensor}_min_{window_size}': g.transform(
                lambda x: x.rolling(window=window_size, min_periods=window_size).min()
            ),
            f'{sensor}_max_{window_size}': g.transform(
                lambda x: x.rolling(window=window_size, min_periods=window_size).max()
            ),
            f'{sensor}_delta_1': g.transform(lambda x: x.diff(1)),
            f'{sensor}_ewm_{window_size}': g.transform(
                lambda x: x.ewm(span=window_size, adjust=False).mean()
            ),
            f'{sensor}_delta_baseline': df[sensor] - df[f'{sensor}_baseline'],
            f'{sensor}_slope_{window_size}': g.transform(
                lambda x: x.rolling(window=window_size, min_periods=window_size)
                .apply(rolling_slope, raw=True)
            )
        }, index=df.index)

        feature_blocks.append(feature_block)

    engineered = pd.concat(feature_blocks, axis=1)
    df = pd.concat([df, engineered], axis=1)
    return df


def nasa_score(y_true, y_pred):
    """
    NASA / PHM-style asymmetric score.
    Late predictions are penalized more strongly than early ones.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    d = y_pred - y_true
    score = np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)
    return float(np.sum(score))


def evaluate(y_true, y_pred, label='set'):
    """
    Return multiple metrics, not only RMSE.
    """
    y_pred = np.maximum(y_pred, 0)

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    score = nasa_score(y_true, y_pred)

    print(f'{label} RMSE: {rmse:.4f}')
    print(f'{label} MAE: {mae:.4f}')
    print(f'{label} R2: {r2:.4f}')
    print(f'{label} NASA Score: {score:.4f}')

    return rmse, mae, r2, score


def evaluate_by_rul_band(y_true, y_pred):
    """
    Split the prediction quality by critical RUL zones.
    Based on some online research this is closer to how maintenance teams think:
    near-failure errors matter more than errors far from failure.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(np.maximum(y_pred, 0))

    bins = [-np.inf, 20, 50, 100, np.inf]
    labels = ['RUL <= 20', '20 < RUL <= 50', '50 < RUL <= 100', 'RUL > 100']

    band_series = pd.cut(y_true, bins=bins, labels=labels)

    rows = []
    for label in labels:
        mask = (band_series == label)

        if mask.sum() == 0:
            continue

        rows.append({
            'Band': label,
            'Count': int(mask.sum()),
            'RMSE': float(np.sqrt(mean_squared_error(y_true[mask], y_pred[mask]))),
            'MAE': float(mean_absolute_error(y_true[mask], y_pred[mask]))
        })

    return pd.DataFrame(rows)


def build_pseudo_test_validation_set(df, feature_cols, window_size, random_state=42):
    """
    Mimic the real test setup:
    for each validation engine, truncate the trajectory before failure,
    then predict only from the last available row.
    """
    rng = np.random.default_rng(random_state)
    pseudo_rows = []

    for unit, group in df.groupby('unit_nr'):
        group = group.sort_values('time_cycles').copy()

        # Need enough history to compute rolling features
        if len(group) <= window_size + 1:
            cutoff_idx = len(group) - 1
        else:
            low = max(window_size - 1, int(0.30 * len(group)))
            high = len(group) - 2 if len(group) - 2 > low else len(group) - 1
            cutoff_idx = int(rng.integers(low, high + 1))

        pseudo_rows.append(group.iloc[[cutoff_idx]])

    pseudo_test_df = pd.concat(pseudo_rows, ignore_index=True)
    pseudo_test_df = pseudo_test_df.dropna(subset=feature_cols).copy()

    return pseudo_test_df

# =============================================================================
# INITIAL TRAIN RUL
# =============================================================================
train = add_remaining_useful_life(train)

print("\nTrain with RUL added:")
print(train[index_names + ['RUL']].head())

# =============================================================================
# EDA - RUL DISTRIBUTION
# =============================================================================
df_max_rul = train[['unit_nr', 'RUL']].groupby('unit_nr').max().reset_index()

plt.figure(figsize=(12, 6))
df_max_rul['RUL'].hist(bins=15)
plt.xlabel('RUL')
plt.ylabel('Frequency')
plt.title('Distribution of Maximum RUL per Engine')
plt.show()

# =============================================================================
# OPTIONAL SENSOR PLOTS
# =============================================================================
def plot_sensor(sensor_name):
    plt.figure(figsize=(13, 5))
    for unit in train['unit_nr'].unique():
        if unit % 10 == 0:
            plt.plot(
                'RUL',
                sensor_name,
                data=train[train['unit_nr'] == unit]
            )

    plt.xlim(250, 0)
    plt.xticks(np.arange(0, 275, 25))
    plt.ylabel(sensor_name)
    plt.xlabel('Remaining Useful Life')
    plt.title(f'{sensor_name} vs RUL')
    plt.show()

# Uncomment if you want the full EDA again
# for sensor_name in sensor_names:
#     plot_sensor(sensor_name)

# =============================================================================
# FEATURE SELECTION
# =============================================================================
# These sensors are removed for FD001 because they show little variation
drop_sensors = [ 's_10', 's_16']
remaining_sensors = [s for s in sensor_names if s not in drop_sensors]

if USE_SETTINGS_AS_FEATURES:
    # Keep setting_1, setting_2, setting_3 in the dataframe.
    # Only remove the weak/non-informative sensors.
    dropped_columns = drop_sensors
else:
    # Remove both operational settings and weak sensors.
    dropped_columns = setting_names + drop_sensors

# =============================================================================
# PREPARE TRAINING DATA
# =============================================================================
train_model_df = train.drop(columns=dropped_columns).copy()

train_model_df = add_engineered_features(
    train_model_df,
    sensor_cols=remaining_sensors,
    window_size=WINDOW_SIZE,
    baseline_cycles=BASELINE_CYCLES
)

# Feature columns to EXCLUDE from model input
exclude_from_features = ['unit_nr', 'time_cycles', 'RUL'] + remaining_sensors
exclude_from_features += [f'{s}_baseline' for s in remaining_sensors]

feature_cols = [col for col in train_model_df.columns if col not in exclude_from_features]

# Drop rows where rolling features are not available yet
train_model_df = train_model_df.dropna(subset=feature_cols).copy()

print("\nTraining dataframe shape after feature engineering:", train_model_df.shape)
print("Number of feature columns:", len(feature_cols))

# =============================================================================
# ENGINE-BASED TRAIN / VALIDATION SPLIT
# =============================================================================
all_units = train_model_df['unit_nr'].unique()

train_units, val_units = train_test_split(
    all_units,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_STATE
)

train_split_df = train_model_df[train_model_df['unit_nr'].isin(train_units)].copy()
val_split_df = train_model_df[train_model_df['unit_nr'].isin(val_units)].copy()

print("\nNumber of engines in training split:", len(train_units))
print("Number of engines in validation split:", len(val_units))
print("Training rows:", train_split_df.shape[0])
print("Validation rows before truncation:", val_split_df.shape[0])

# =============================================================================
# PSEUDO-TEST VALIDATION SET
# =============================================================================
val_pseudo_test_df = build_pseudo_test_validation_set(
    val_split_df,
    feature_cols=feature_cols,
    window_size=WINDOW_SIZE,
    random_state=RANDOM_STATE
)

print("Validation rows after truncation:", val_pseudo_test_df.shape[0])

# =============================================================================
# FINAL TRAIN / VALIDATION MATRICES
# =============================================================================
# Training uses all available rows from training engines
X_train = train_split_df[feature_cols]
y_train_uncapped = train_split_df['RUL']
if RUL_CAP is None:
    y_train = y_train_uncapped.copy()
else:
    y_train = y_train_uncapped.clip(upper=RUL_CAP)

# Validation uses one truncated last row per validation engine
X_val = val_pseudo_test_df[feature_cols]
y_val = val_pseudo_test_df['RUL']

print("\nX_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)
print("X_val shape:", X_val.shape)
print("y_val shape:", y_val.shape)

# =============================================================================
# PREPARE TEST DATA
# =============================================================================
test_model_df = test.drop(columns=dropped_columns).copy()

test_model_df = add_engineered_features(
    test_model_df,
    sensor_cols=remaining_sensors,
    window_size=WINDOW_SIZE,
    baseline_cycles=BASELINE_CYCLES
)

test_model_df = test_model_df.dropna(subset=feature_cols).copy()

# Keep only the last valid row per engine
test_last = test_model_df.groupby('unit_nr').last().reset_index()

# Attach official RUL labels
y_test_with_unit = y_test_file.copy()
y_test_with_unit['unit_nr'] = np.arange(1, len(y_test_with_unit) + 1)

test_last = test_last.merge(y_test_with_unit, on='unit_nr', how='inner')

X_test = test_last[feature_cols]
y_test = test_last['RUL']

print("\nX_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

# =============================================================================
# SCALE FEATURES FOR LINEAR REGRESSION
# =============================================================================
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# =============================================================================
# LINEAR REGRESSION
# =============================================================================
print("\n" + "=" * 70)
print("LINEAR REGRESSION")
print("=" * 70)

lm = LinearRegression()
lm.fit(X_train_scaled, y_train)

y_hat_train_lr = np.maximum(lm.predict(X_train_scaled), 0)
y_hat_val_lr = np.maximum(lm.predict(X_val_scaled), 0)
y_hat_test_lr = np.maximum(lm.predict(X_test_scaled), 0)

print("\nLinear Regression - TRAIN")
lr_train_rmse, lr_train_mae, lr_train_r2, lr_train_score = evaluate(
    y_train_uncapped,
    y_hat_train_lr,
    'train'
)

print("\nLinear Regression - VALIDATION")
lr_val_rmse, lr_val_mae, lr_val_r2, lr_val_score = evaluate(
    y_val,
    y_hat_val_lr,
    'validation'
)

print("\nLinear Regression - TEST")
lr_test_rmse, lr_test_mae, lr_test_r2, lr_test_score = evaluate(
    y_test,
    y_hat_test_lr,
    'test'
)

# =============================================================================
# RANDOM FOREST
# =============================================================================
print("\n" + "=" * 70)
print("RANDOM FOREST")
print("=" * 70)

rf = RandomForestRegressor(
    n_estimators=400,
    max_depth=18,
    min_samples_split=10,
    min_samples_leaf=4,
    max_features='sqrt',
    random_state=RANDOM_STATE,
    n_jobs=-1
)

rf.fit(X_train, y_train)

y_hat_train_rf = np.maximum(rf.predict(X_train), 0)
y_hat_val_rf = np.maximum(rf.predict(X_val), 0)
y_hat_test_rf = np.maximum(rf.predict(X_test), 0)

print("\nRandom Forest - TRAIN")
rf_train_rmse, rf_train_mae, rf_train_r2, rf_train_score = evaluate(
    y_train_uncapped,
    y_hat_train_rf,
    'train'
)

print("\nRandom Forest - VALIDATION")
rf_val_rmse, rf_val_mae, rf_val_r2, rf_val_score = evaluate(
    y_val,
    y_hat_val_rf,
    'validation'
)

print("\nRandom Forest - TEST")
rf_test_rmse, rf_test_mae, rf_test_r2, rf_test_score = evaluate(
    y_test,
    y_hat_test_rf,
    'test'
)

# =============================================================================
# SUMMARY TABLES
# =============================================================================
validation_summary = pd.DataFrame({
    'Model': ['Linear Regression', 'Random Forest'],
    'Train_RMSE': [lr_train_rmse, rf_train_rmse],
    'Train_MAE': [lr_train_mae, rf_train_mae],
    'Train_R2': [lr_train_r2, rf_train_r2],
    'Train_NASA_Score': [lr_train_score, rf_train_score],
    'Validation_RMSE': [lr_val_rmse, rf_val_rmse],
    'Validation_MAE': [lr_val_mae, rf_val_mae],
    'Validation_R2': [lr_val_r2, rf_val_r2],
    'Validation_NASA_Score': [lr_val_score, rf_val_score]
})

print("\n" + "=" * 70)
print("VALIDATION SUMMARY")
print("=" * 70)
print(validation_summary)

if rf_val_rmse < lr_val_rmse:
    best_model_name = 'Random Forest'
else:
    best_model_name = 'Linear Regression'

print(f"\nBest model selected from validation: {best_model_name}")

test_summary = pd.DataFrame({
    'Model': ['Linear Regression', 'Random Forest'],
    'Test_RMSE': [lr_test_rmse, rf_test_rmse],
    'Test_MAE': [lr_test_mae, rf_test_mae],
    'Test_R2': [lr_test_r2, rf_test_r2],
    'Test_NASA_Score': [lr_test_score, rf_test_score]
})

print("\n" + "=" * 70)
print("TEST SUMMARY")
print("=" * 70)
print(test_summary)

# =============================================================================
# ERROR BY RUL BANDS
# =============================================================================
print("\n" + "=" * 70)
print("RANDOM FOREST TEST ERROR BY RUL BAND")
print("=" * 70)

rf_band_summary = evaluate_by_rul_band(y_test, y_hat_test_rf)
print(rf_band_summary)

# =============================================================================
# RESULTS TABLES
# =============================================================================
results_lr = pd.DataFrame({
    'Actual_RUL': y_test.values,
    'Predicted_RUL_LR': y_hat_test_lr
})

results_rf = pd.DataFrame({
    'Actual_RUL': y_test.values,
    'Predicted_RUL_RF': y_hat_test_rf
})

comparison_results = pd.DataFrame({
    'Actual_RUL': y_test.values,
    'Predicted_LR': y_hat_test_lr,
    'Predicted_RF': y_hat_test_rf
})

print("\nSample Linear Regression test predictions:")
print(results_lr.head(10))

print("\nSample Random Forest test predictions:")
print(results_rf.head(10))

print("\nComparison of predictions:")
print(comparison_results.head(10))

# =============================================================================
# SIMPLE MAINTENANCE DECISION LAYER
# =============================================================================
def maintenance_action_from_rul(rul_value):
    if rul_value <= 15:
        return 'Urgent maintenance'
    elif rul_value <= 30:
        return 'Schedule maintenance soon'
    elif rul_value <= 60:
        return 'Inspection recommended'
    else:
        return 'Normal monitoring'

results_rf['Maintenance_Action'] = results_rf['Predicted_RUL_RF'].apply(
    maintenance_action_from_rul
)

print("\nRandom Forest test predictions with maintenance action:")
print(results_rf.head(10))

# =============================================================================
# PLOTS
# =============================================================================
# Validation RMSE comparison
plt.figure(figsize=(10, 6))
plt.bar(validation_summary['Model'], validation_summary['Validation_RMSE'])
plt.ylabel('Validation RMSE')
plt.title(f'Validation RMSE Comparison ({DATASET_NAME}, Window Size = {WINDOW_SIZE})')
plt.show()

# Test RMSE comparison
plt.figure(figsize=(10, 6))
plt.bar(test_summary['Model'], test_summary['Test_RMSE'])
plt.ylabel('Test RMSE')
plt.title(f'Test RMSE Comparison ({DATASET_NAME}, Window Size = {WINDOW_SIZE})')
plt.show()

# Actual vs Predicted - Linear Regression (Scatter Plot)
plt.figure(figsize=(8, 8))
plt.scatter(y_test, y_hat_test_lr, alpha=0.7)
min_val_lr = min(y_test.min(), y_hat_test_lr.min())
max_val_lr = max(y_test.max(), y_hat_test_lr.max())
plt.plot([min_val_lr, max_val_lr], [min_val_lr, max_val_lr], linestyle='--')
plt.xlabel('Actual RUL')
plt.ylabel('Predicted RUL')
plt.title(f'Actual vs Predicted RUL on Test Set - Linear Regression ({DATASET_NAME})')
plt.tight_layout()
plt.show()

# Actual vs Predicted - Random Forest (Scatter Plot)
plt.figure(figsize=(8, 8))
plt.scatter(y_test, y_hat_test_rf, alpha=0.7)
min_val_rf = min(y_test.min(), y_hat_test_rf.min())
max_val_rf = max(y_test.max(), y_hat_test_rf.max())
plt.plot([min_val_rf, max_val_rf], [min_val_rf, max_val_rf], linestyle='--')
plt.xlabel('Actual RUL')
plt.ylabel('Predicted RUL')
plt.title(f'Actual vs Predicted RUL on Test Set - Random Forest ({DATASET_NAME})')
plt.tight_layout()
plt.show()

# Random Forest feature importance
feature_importance = pd.DataFrame({
    'Feature': feature_cols,
    'Importance': rf.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nTop 20 Random Forest features:")
print(feature_importance.head(20))

plt.figure(figsize=(12, 8))
plt.barh(
    feature_importance.head(20)['Feature'][::-1],
    feature_importance.head(20)['Importance'][::-1]
)
plt.xlabel('Importance')
plt.title('Top 20 Random Forest Feature Importances')
plt.show()

# Error by band plot
plt.figure(figsize=(10, 6))
plt.bar(rf_band_summary['Band'], rf_band_summary['RMSE'])
plt.ylabel('RMSE')
plt.title('Random Forest Test RMSE by RUL Band')
plt.xticks(rotation=15)
plt.show()










#
# Extra information used in the thesis to justify certain statments
#
# =============================================================================
# TABLE 3.5.1 - Preliminary interpretation of selected sensors
# =============================================================================
selected_sensors = ['s_1', 's_5', 's_11', 's_12']

interpretation_table = pd.DataFrame({
    'Sensor': selected_sensors,
    'Std_Dev': [train[s].std() for s in selected_sensors],
    'Preliminary_Interpretation': [
        'Low apparent variation',
        'Weak variation',
        'Potentially informative trend',
        'Potentially informative trend'
    ]
})

print(interpretation_table)

# =============================================================================
# FIGURES 3.5.2 - Selected sensor trajectories versus RUL
# =============================================================================
def plot_selected_sensor(df, sensor_name, units_to_plot=None):
    plt.figure(figsize=(10, 6))

    if units_to_plot is None:
        units_to_plot = [u for u in df['unit_nr'].unique() if u % 10 == 0]

    for unit in units_to_plot:
        unit_data = df[df['unit_nr'] == unit]
        plt.plot(unit_data['RUL'], unit_data[sensor_name], alpha=0.8)

    plt.xlim(df['RUL'].max(), 0)   # reverse axis: healthy -> failure
    plt.xlabel('Remaining Useful Life')
    plt.ylabel(sensor_name)
    plt.title(f'{sensor_name} Trajectories versus RUL in FD001')
    plt.tight_layout()
    plt.show()

#plot_selected_sensor(train, 's_11')
#plot_selected_sensor(train, 's_12')
#plot_selected_sensor(train, 's_1')
#plot_selected_sensor(train, 's_5')


# =============================================================================
# CHECK SENSOR STANDARD DEVIATION
# Sensors with std close to 0 may be removed
# =============================================================================
sensor_std = train[sensor_names].std().sort_values()

sensor_std_table = pd.DataFrame({
    'Sensor': sensor_std.index,
    'Std_Dev': sensor_std.values
})

print(sensor_std_table)

# =============================================================================
# VISUAL CHECK OF SELECTED SENSORS - STANDARDIZED
# Makes sensors comparable even if they have different units/scales
# =============================================================================
def plot_selected_sensors_standardized(df, sensors_to_plot, units_step=10):
    for sensor in sensors_to_plot:
        plt.figure(figsize=(10, 5))

        # standardize this sensor globally
        sensor_mean = df[sensor].mean()
        sensor_std = df[sensor].std()

        if sensor_std == 0:
            df_plot = df.copy()
            df_plot[f'{sensor}_scaled'] = 0.0
        else:
            df_plot = df.copy()
            df_plot[f'{sensor}_scaled'] = (df_plot[sensor] - sensor_mean) / sensor_std

        for unit in df_plot['unit_nr'].unique():
            if unit % units_step == 0:
                unit_data = df_plot[df_plot['unit_nr'] == unit]
                plt.plot(unit_data['RUL'], unit_data[f'{sensor}_scaled'], alpha=0.6)

        plt.xlim(df_plot['RUL'].max(), 0)
        plt.xlabel('Remaining Useful Life')
        plt.ylabel(f'{sensor} (standardized)')
        plt.title(f'{sensor} vs RUL - standardized')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

# example
sensors_to_check = ['s_19']
plot_selected_sensors_standardized(train, sensors_to_check, units_step=10)




#
# =============================================================================
# SENSOR SCREENING TABLE
# =============================================================================
sensor_summary = pd.DataFrame({
    'Sensor': sensor_names,
    'Std_Dev': [train[s].std() for s in sensor_names],
    'Min': [train[s].min() for s in sensor_names],
    'Max': [train[s].max() for s in sensor_names],
    'Range': [train[s].max() - train[s].min() for s in sensor_names],
    'Unique_Values': [train[s].nunique() for s in sensor_names]
}).sort_values(by='Std_Dev')

print(sensor_summary.to_string(index=False))
