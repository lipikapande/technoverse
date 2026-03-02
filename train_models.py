# ============================================================
# AEGIS - Model Training Script
# ============================================================
# Run this ONCE before starting the server:
#   python train_models.py
#
# This trains and saves:
#   - Yield prediction model (XGBoost)
#   - Contamination CV model (Random Forest on image features)
#   - Feature scaler
# ============================================================

import numpy as np
import pandas as pd
import pickle
import os
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score
import xgboost as xgb

os.makedirs("models", exist_ok=True)

print("=" * 55)
print("  AEGIS - Model Training")
print("=" * 55)


# ─────────────────────────────────────────────────────────────
# PART 1: YIELD PREDICTION MODEL
# ─────────────────────────────────────────────────────────────
print("\n[1/3] Generating fermentation dataset...")

np.random.seed(42)
N = 2000

temperature      = np.random.uniform(25, 40, N)
pH               = np.random.uniform(5.5, 8.5, N)
dissolved_oxygen = np.random.uniform(10, 60, N)
nutrient_conc    = np.random.uniform(5, 35, N)
duration_hours   = np.random.uniform(24, 120, N)
agitation_rpm    = np.random.uniform(100, 400, N)
contamination    = np.random.choice([0.0, 0.5, 0.9], N, p=[0.80, 0.12, 0.08])

def compute_yield(temp, ph, do2, nut, dur, rpm, contam):
    base = 100
    y = (base
         - 1.5 * (temp - 32)**2
         - 10  * (ph - 7.0)**2
         + 0.3 * do2
         + 0.8 * nut
         + 0.2 * dur
         - 0.001 * (rpm - 250)**2
         - 25  * contam
         + np.random.normal(0, 4, len(temp)))
    return np.maximum(0, y)

yields = compute_yield(temperature, pH, dissolved_oxygen,
                       nutrient_conc, duration_hours, agitation_rpm, contamination)

df = pd.DataFrame({
    "temperature": temperature, "pH": pH,
    "dissolved_oxygen": dissolved_oxygen, "nutrient_conc": nutrient_conc,
    "duration_hours": duration_hours, "agitation_rpm": agitation_rpm,
    "contamination": contamination, "enzyme_yield": yields
})

features = ["temperature", "pH", "dissolved_oxygen",
            "nutrient_conc", "duration_hours", "agitation_rpm", "contamination"]

X = df[features].values
y = df["enzyme_yield"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

print("[2/3] Training XGBoost yield prediction model...")
yield_model = xgb.XGBRegressor(
    n_estimators=200, learning_rate=0.08,
    max_depth=6, subsample=0.8,
    colsample_bytree=0.8, random_state=42, verbosity=0
)
yield_model.fit(X_train_s, y_train)

preds = yield_model.predict(X_test_s)
mae = mean_absolute_error(y_test, preds)
r2  = r2_score(y_test, preds)
print(f"   ✅ Yield Model — MAE: {mae:.2f} U/mL  |  R²: {r2:.4f}")

with open("models/yield_model.pkl", "wb") as f:
    pickle.dump(yield_model, f)
with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
print("   💾 Saved: models/yield_model.pkl, models/scaler.pkl")


# ─────────────────────────────────────────────────────────────
# PART 2: CV CONTAMINATION MODEL
# ─────────────────────────────────────────────────────────────
print("\n[3/3] Training contamination detection model...")
print("   (Using synthetic image features — replace with real images later)")

# Simulate image feature vectors for 3 classes
# In production: extract these from real microscopy images
np.random.seed(99)
n_per_class = 400

def make_image_features(class_type, n):
    """Simulate image feature distributions per contamination type."""
    if class_type == "sterile":
        # Uniform, low-variance, slightly pink/beige
        r = np.random.normal(0.75, 0.05, n)
        g = np.random.normal(0.65, 0.05, n)
        b = np.random.normal(0.60, 0.05, n)
        texture = np.random.normal(0.02, 0.005, n)
        spatial_var = np.random.normal(0.01, 0.003, n)
    elif class_type == "bacterial":
        # Darker spots, higher contrast/texture
        r = np.random.normal(0.60, 0.12, n)
        g = np.random.normal(0.55, 0.10, n)
        b = np.random.normal(0.50, 0.10, n)
        texture = np.random.normal(0.08, 0.02, n)
        spatial_var = np.random.normal(0.06, 0.02, n)
    else:  # fungal
        # Greenish tint, high texture (mycelial growth)
        r = np.random.normal(0.50, 0.10, n)
        g = np.random.normal(0.65, 0.08, n)
        b = np.random.normal(0.45, 0.08, n)
        texture = np.random.normal(0.15, 0.03, n)
        spatial_var = np.random.normal(0.12, 0.03, n)

    # Build 21-feature vector matching app.py's extract_image_features()
    features = np.column_stack([
        r, np.abs(np.random.normal(0.05, 0.01, n)),  # R mean, std
        np.clip(r - 0.2, 0, 1), np.clip(r + 0.2, 0, 1),  # R min, max
        g, np.abs(np.random.normal(0.05, 0.01, n)),
        np.clip(g - 0.2, 0, 1), np.clip(g + 0.2, 0, 1),
        b, np.abs(np.random.normal(0.05, 0.01, n)),
        np.clip(b - 0.2, 0, 1), np.clip(b + 0.2, 0, 1),
        (r + g + b) / 3,     # gray mean
        texture,              # gray std
        texture * 0.8,        # h_diff
        texture * 0.9,        # v_diff
        r / (g + 1e-6),       # R/G ratio
        b / (g + 1e-6),       # B/G ratio
        r / (b + 1e-6),       # R/B ratio
        spatial_var,          # quadrant variance (proxy)
        np.random.normal(0.5, 0.05, n),  # filler for 21 features
    ])
    return features

X_cv = np.vstack([
    make_image_features("sterile",   n_per_class),
    make_image_features("bacterial", n_per_class),
    make_image_features("fungal",    n_per_class),
])
y_cv = np.array(
    ["sterile"]   * n_per_class +
    ["bacterial"] * n_per_class +
    ["fungal"]    * n_per_class
)

X_cv_train, X_cv_test, y_cv_train, y_cv_test = train_test_split(
    X_cv, y_cv, test_size=0.2, random_state=42
)

cv_model = RandomForestClassifier(
    n_estimators=150, max_depth=10, random_state=42
)
cv_model.fit(X_cv_train, y_cv_train)

cv_preds = cv_model.predict(X_cv_test)
acc = accuracy_score(y_cv_test, cv_preds)
print(f"   ✅ CV Model — Accuracy: {acc*100:.1f}%")

with open("models/cv_model.pkl", "wb") as f:
    pickle.dump(cv_model, f)
print("   💾 Saved: models/cv_model.pkl")

print("\n" + "=" * 55)
print("  ✅ All models trained and saved!")
print("  Now run: uvicorn app:app --reload")
print("=" * 55)