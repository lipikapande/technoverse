# ============================================================
# AEGIS - Enzyme Production Intelligence System
# MODULE 1: Yield Prediction Model (Starter Code)
# ============================================================
# Team: Lipika, Pushti, Archi, ShreeRaksha, ShreeVarsha
#
# HOW TO RUN THIS:
# 1. Install required libraries (run this in your terminal):
#    pip install pandas numpy scikit-learn xgboost matplotlib seaborn
#
# 2. Run the script:
#    python aegis_yield_prediction_starter.py
# ============================================================


# --- STEP 1: Import Libraries ---
# These are tools we need. Think of them as toolboxes.

import pandas as pd          # for handling data tables
import numpy as np           # for math operations
import matplotlib.pyplot as plt  # for plotting graphs
import seaborn as sns        # for prettier graphs

from sklearn.model_selection import train_test_split  # to split data
from sklearn.preprocessing import StandardScaler      # to normalize data
from sklearn.ensemble import RandomForestRegressor    # ML model option 1
from sklearn.metrics import mean_absolute_error, r2_score  # to measure accuracy
import xgboost as xgb        # ML model option 2 (usually better)

print("✅ Libraries loaded successfully!\n")


# --- STEP 2: Generate Synthetic Fermentation Data ---
# Since we don't have real factory data yet, we simulate it.
# This is completely normal in ML research!
# Later you can swap this with real data from the datasets we found.

np.random.seed(42)  # makes results reproducible (same random numbers each time)
n_samples = 1000    # number of fermentation batch records

# Simulate realistic fermentation parameter ranges
data = {
    # Temperature in Celsius (optimal range for enzyme production: 28-37°C)
    'temperature':       np.random.uniform(25, 40, n_samples),
    
    # pH level (optimal range: 6.5-7.5)
    'pH':                np.random.uniform(5.5, 8.5, n_samples),
    
    # Dissolved oxygen percentage (optimal: 20-40%)
    'dissolved_oxygen':  np.random.uniform(10, 60, n_samples),
    
    # Nutrient concentration in g/L (optimal: 15-25)
    'nutrient_conc':     np.random.uniform(5, 35, n_samples),
    
    # Fermentation duration in hours (typical: 48-96 hours)
    'duration_hours':    np.random.uniform(24, 120, n_samples),
    
    # Agitation speed in RPM
    'agitation_rpm':     np.random.uniform(100, 400, n_samples),
    
    # Whether contamination was detected (0 = clean, 1 = contaminated)
    'contamination':     np.random.choice([0, 1], n_samples, p=[0.85, 0.15]),
}

df = pd.DataFrame(data)

# --- Create a realistic yield formula ---
# Real yield depends on how close parameters are to optimal values
# This formula mimics that relationship

def calculate_yield(row):
    """
    Simulates enzyme yield (in U/mL - units per milliliter)
    based on fermentation conditions.
    """
    base_yield = 100  # baseline yield
    
    # Temperature effect: best around 32°C
    temp_effect = -0.5 * (row['temperature'] - 32) ** 2
    
    # pH effect: best around 7.0
    ph_effect = -8 * (row['pH'] - 7.0) ** 2
    
    # Oxygen effect: more oxygen = better (up to a point)
    oxygen_effect = 0.3 * row['dissolved_oxygen']
    
    # Nutrient effect: more nutrients = better yield
    nutrient_effect = 0.8 * row['nutrient_conc']
    
    # Duration effect: longer fermentation can increase yield
    duration_effect = 0.2 * row['duration_hours']
    
    # Agitation effect: moderate agitation is best
    agitation_effect = -0.001 * (row['agitation_rpm'] - 250) ** 2
    
    # Contamination dramatically reduces yield
    contamination_penalty = -40 * row['contamination']
    
    # Add some random noise (real data is never perfect)
    noise = np.random.normal(0, 5)
    
    yield_value = (base_yield + temp_effect + ph_effect + 
                   oxygen_effect + nutrient_effect + duration_effect + 
                   agitation_effect + contamination_penalty + noise)
    
    return max(0, yield_value)  # yield can't be negative

df['enzyme_yield'] = df.apply(calculate_yield, axis=1)

# Add a binary "batch_success" column (yield > 80 U/mL = success)
df['batch_success'] = (df['enzyme_yield'] > 80).astype(int)

print(f"✅ Dataset created with {len(df)} fermentation records")
print(f"\n📊 Dataset Preview:")
print(df.head())
print(f"\n📈 Yield Statistics:")
print(df['enzyme_yield'].describe().round(2))
print(f"\n✅ Batch Success Rate: {df['batch_success'].mean()*100:.1f}%\n")


# --- STEP 3: Explore the Data (EDA) ---
# Always look at your data before training models!

print("📊 Generating exploratory plots...\n")

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('AEGIS - Fermentation Parameter Distributions', fontsize=16, fontweight='bold')

params = ['temperature', 'pH', 'dissolved_oxygen', 'nutrient_conc', 'duration_hours', 'agitation_rpm']
colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0', '#F44336', '#00BCD4']

for i, (param, color) in enumerate(zip(params, colors)):
    row, col = i // 3, i % 3
    axes[row, col].hist(df[param], bins=30, color=color, alpha=0.7, edgecolor='black')
    axes[row, col].set_title(f'{param.replace("_", " ").title()}')
    axes[row, col].set_xlabel('Value')
    axes[row, col].set_ylabel('Count')

plt.tight_layout()
plt.savefig('aegis_parameter_distributions.png', dpi=150, bbox_inches='tight')
print("✅ Saved: aegis_parameter_distributions.png")
plt.close()

# Correlation heatmap - shows which parameters most affect yield
plt.figure(figsize=(10, 8))
corr_matrix = df[params + ['enzyme_yield']].corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', 
            square=True, linewidths=0.5)
plt.title('AEGIS - Feature Correlation with Enzyme Yield', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('aegis_correlation_heatmap.png', dpi=150, bbox_inches='tight')
print("✅ Saved: aegis_correlation_heatmap.png")
plt.close()


# --- STEP 4: Prepare Data for ML ---

# Define features (X) and target (y)
feature_columns = ['temperature', 'pH', 'dissolved_oxygen', 
                   'nutrient_conc', 'duration_hours', 'agitation_rpm', 'contamination']
X = df[feature_columns]
y = df['enzyme_yield']

# Split into training and testing sets (80% train, 20% test)
# We train on one set, then evaluate on data the model has NEVER seen
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n📚 Training samples: {len(X_train)}")
print(f"🧪 Testing samples:  {len(X_test)}\n")

# Scale features (puts all values on same scale - important for some models)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # use same scaler, don't refit!


# --- STEP 5: Train Models ---

print("🤖 Training Random Forest model...")
rf_model = RandomForestRegressor(
    n_estimators=100,   # number of decision trees
    max_depth=10,       # how deep each tree can go
    random_state=42
)
rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)

print("🤖 Training XGBoost model...")
xgb_model = xgb.XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    random_state=42,
    verbosity=0
)
xgb_model.fit(X_train, y_train)
xgb_predictions = xgb_model.predict(X_test)


# --- STEP 6: Evaluate Models ---

def evaluate_model(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"  {name}:")
    print(f"    MAE (Mean Absolute Error): {mae:.2f} U/mL  (lower = better)")
    print(f"    R² Score:                  {r2:.4f}        (1.0 = perfect)")
    return mae, r2

print("\n📊 Model Performance:")
print("-" * 50)
rf_mae, rf_r2   = evaluate_model("Random Forest", y_test, rf_predictions)
xgb_mae, xgb_r2 = evaluate_model("XGBoost      ", y_test, xgb_predictions)
print("-" * 50)

best_model_name = "XGBoost" if xgb_r2 > rf_r2 else "Random Forest"
best_predictions = xgb_predictions if xgb_r2 > rf_r2 else rf_predictions
print(f"\n🏆 Best model: {best_model_name}")


# --- STEP 7: Feature Importance ---
# Which parameters matter most for yield?

print("\n🔍 Feature Importance (XGBoost):")
importance = pd.DataFrame({
    'Feature': feature_columns,
    'Importance': xgb_model.feature_importances_
}).sort_values('Importance', ascending=False)

for _, row in importance.iterrows():
    bar = '█' * int(row['Importance'] * 100)
    print(f"  {row['Feature']:20s} {bar} {row['Importance']:.3f}")

plt.figure(figsize=(10, 6))
colors_imp = ['#FF6B6B' if imp > 0.2 else '#4ECDC4' for imp in importance['Importance']]
bars = plt.bar(importance['Feature'], importance['Importance'], color=colors_imp, edgecolor='black')
plt.title('AEGIS - Feature Importance for Yield Prediction', fontsize=14, fontweight='bold')
plt.xlabel('Fermentation Parameters')
plt.ylabel('Importance Score')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('aegis_feature_importance.png', dpi=150, bbox_inches='tight')
print("\n✅ Saved: aegis_feature_importance.png")
plt.close()


# --- STEP 8: Make a Prediction on New Data ---
# This is what your dashboard will do in real time!

print("\n" + "="*55)
print("🔮 REAL-TIME PREDICTION DEMO")
print("="*55)

new_batch = pd.DataFrame({
    'temperature':      [32.5],   # °C
    'pH':               [7.1],    
    'dissolved_oxygen': [35.0],   # %
    'nutrient_conc':    [20.0],   # g/L
    'duration_hours':   [72.0],   # hours
    'agitation_rpm':    [250.0],  # RPM
    'contamination':    [0],      # 0 = clean
})

predicted_yield = xgb_model.predict(new_batch)[0]
risk_score = max(0, min(100, (1 - predicted_yield/150) * 100))
success_prob = min(100, max(0, (predicted_yield / 80) * 100))

print(f"\nInput Parameters:")
for col in new_batch.columns:
    print(f"  {col:20s}: {new_batch[col].values[0]}")

print(f"\n📊 Prediction Results:")
print(f"  Predicted Yield    : {predicted_yield:.1f} U/mL")
print(f"  Batch Success Prob : {success_prob:.1f}%")
print(f"  Risk Score         : {risk_score:.1f}%")

if predicted_yield > 100:
    print(f"\n  ✅ STATUS: EXCELLENT BATCH — Proceed with current settings")
elif predicted_yield > 80:
    print(f"\n  ⚠️  STATUS: GOOD BATCH — Minor adjustments may improve yield")
else:
    print(f"\n  ❌ STATUS: AT RISK — Review parameters before proceeding")

print("\n" + "="*55)
print("✅ AEGIS Yield Prediction Module Complete!")
print("Next step: Build the Computer Vision contamination detector")
print("="*55)