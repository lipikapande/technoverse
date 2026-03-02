# ============================================================
# AEGIS - Backend API
# ============================================================
# HOW TO RUN:
#   pip install fastapi uvicorn scikit-learn xgboost numpy pandas pillow python-multipart
#   python train_models.py        ← run this FIRST (only once)
#   uvicorn app:app --reload      ← then run this to start server
#
# Then open aegis_demo.html in your browser
# ============================================================

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
import pickle
import io
from PIL import Image
import base64

app = FastAPI(title="AEGIS API", version="1.0.0")

# Allow the HTML frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Load trained models on startup ──────────────────────────
print("Loading AEGIS models...")
try:
    with open("models/yield_model.pkl", "rb") as f:
        yield_model = pickle.load(f)
    with open("models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("models/cv_model.pkl", "rb") as f:
        cv_model = pickle.load(f)
    print("✅ All models loaded successfully")
except FileNotFoundError:
    print("⚠️  Models not found. Run train_models.py first!")
    yield_model = None
    cv_model = None
    scaler = None


# ─── Helper: Extract image features ──────────────────────────
def extract_image_features(image_bytes):
    """
    Extracts numerical features from a culture image.
    In a production system this would be a CNN (EfficientNet).
    Here we extract color/texture statistics — still meaningful!
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((128, 128))
    arr = np.array(img, dtype=np.float32) / 255.0

    features = []

    # Color channel statistics (mean, std per channel)
    for channel in range(3):
        ch = arr[:, :, channel]
        features += [ch.mean(), ch.std(), ch.min(), ch.max()]

    # Brightness and contrast
    gray = arr.mean(axis=2)
    features += [gray.mean(), gray.std()]

    # Texture: variance of local differences (simple edge proxy)
    h_diff = np.abs(np.diff(gray, axis=0)).mean()
    v_diff = np.abs(np.diff(gray, axis=1)).mean()
    features += [h_diff, v_diff]

    # Color ratios (useful for detecting fungal/bacterial growth)
    r, g, b = arr[:,:,0].mean(), arr[:,:,1].mean(), arr[:,:,2].mean()
    features += [r/(g+1e-6), b/(g+1e-6), r/(b+1e-6)]

    # Quadrant analysis (contamination often appears in patches)
    h, w = gray.shape
    quadrants = [
        gray[:h//2, :w//2].mean(), gray[:h//2, w//2:].mean(),
        gray[h//2:, :w//2].mean(), gray[h//2:, w//2:].mean()
    ]
    features += quadrants
    features.append(np.std(quadrants))  # spatial variance

    return np.array(features, dtype=np.float32)


# ─── API Routes ───────────────────────────────────────────────

@app.get("/")
def root():
    return {"message": "AEGIS API is running", "status": "online"}


@app.get("/health")
def health():
    return {
        "yield_model": "loaded" if yield_model else "not loaded",
        "cv_model":    "loaded" if cv_model else "not loaded",
    }


@app.post("/analyze")
async def analyze(
    # Sensor parameters
    temperature:      float = Form(...),
    pH:               float = Form(...),
    dissolved_oxygen: float = Form(...),
    nutrient_conc:    float = Form(...),
    duration_hours:   float = Form(...),
    agitation_rpm:    float = Form(...),
    # Optional image
    image: UploadFile = File(None),
):
    """
    Main endpoint — takes sensor readings + optional culture image.
    Returns contamination classification, yield prediction, risk score.
    """

    result = {}

    # ── Step 1: Computer Vision (if image provided) ──────────
    contamination_score = 0.0  # 0 = clean, higher = more contaminated
    contam_class = "sterile"
    contam_confidence = 0.95
    image_features_used = False

    if image and image.filename:
        image_bytes = await image.read()
        image_features_used = True

        if cv_model:
            features = extract_image_features(image_bytes)
            proba = cv_model.predict_proba([features])[0]
            classes = cv_model.classes_  # ['bacterial', 'fungal', 'sterile']
            contam_class = classes[np.argmax(proba)]
            contam_confidence = float(np.max(proba))

            # Map to contamination score for yield penalty
            contam_map = {"sterile": 0.0, "bacterial": 0.5, "fungal": 0.9}
            contamination_score = contam_map.get(contam_class, 0.0)
        else:
            # Fallback: analyze image color as proxy
            img_bytes_io = io.BytesIO(image_bytes)
            img = Image.open(img_bytes_io).convert("RGB")
            arr = np.array(img, dtype=np.float32) / 255.0
            green_dominance = arr[:,:,1].mean() - arr[:,:,0].mean()
            if green_dominance > 0.05:
                contam_class = "fungal"
                contam_confidence = 0.72
                contamination_score = 0.9
            elif arr[:,:,0].std() > 0.15:
                contam_class = "bacterial"
                contam_confidence = 0.68
                contamination_score = 0.5
            else:
                contam_class = "sterile"
                contam_confidence = 0.85
                contamination_score = 0.0

    result["contamination"] = {
        "class":      contam_class,
        "confidence": round(contam_confidence * 100, 1),
        "image_used": image_features_used,
        "score":      contamination_score,
    }

    # ── Step 2: Yield Prediction ─────────────────────────────
    sensor_features = np.array([[
        temperature, pH, dissolved_oxygen,
        nutrient_conc, duration_hours, agitation_rpm,
        contamination_score  # contamination feeds into yield model
    ]])

    if yield_model and scaler:
        scaled = scaler.transform(sensor_features)
        predicted_yield = float(yield_model.predict(scaled)[0])
    else:
        # Fallback formula if model not loaded
        base = 100
        predicted_yield = (
            base
            - 1.5 * (temperature - 32)**2
            - 10  * (pH - 7.0)**2
            + 0.3 * dissolved_oxygen
            + 0.8 * nutrient_conc
            + 0.2 * duration_hours
            - 0.001 * (agitation_rpm - 250)**2
            - 25  * contamination_score
        )

    predicted_yield = max(0.0, round(predicted_yield, 1))

    # ── Step 3: Risk Scoring ─────────────────────────────────
    # Combine yield prediction + contamination + parameter deviations
    param_risk = 0.0
    if temperature < 28 or temperature > 37: param_risk += 0.15
    if pH < 6.5 or pH > 7.8:                param_risk += 0.15
    if dissolved_oxygen < 20:               param_risk += 0.10
    if nutrient_conc < 10:                  param_risk += 0.10

    yield_risk = max(0, (80 - predicted_yield) / 80)
    contam_risk = contamination_score * 0.4

    total_risk = min(1.0, param_risk + yield_risk * 0.4 + contam_risk)
    risk_pct = round(total_risk * 100, 1)
    success_pct = round(max(0, min(100, (predicted_yield / 80) * 100)), 1)
    efficiency = round(min(100, (predicted_yield / 120) * 100), 1)

    result["yield"] = {
        "predicted_uml": predicted_yield,
        "risk_score":    risk_pct,
        "success_prob":  success_pct,
        "efficiency":    efficiency,
    }

    # ── Step 4: Recommendations ──────────────────────────────
    recs = []

    if contam_class == "bacterial":
        recs.append({"level": "critical", "text": "CRITICAL: Bacterial contamination confirmed. Initiate sterilization protocol. Isolate bioreactor immediately."})
    elif contam_class == "fungal":
        recs.append({"level": "critical", "text": "CRITICAL: Fungal growth detected. Halt fermentation. Review air filtration and sterilization procedures."})

    if temperature < 30 or temperature > 35:
        dev = round(abs(temperature - 32), 1)
        recs.append({"level": "warning", "text": f"Temperature at {temperature}°C deviates {dev}°C from optimal (32°C). Adjust to reduce yield loss."})

    if pH < 6.5 or pH > 7.5:
        recs.append({"level": "warning", "text": f"pH at {pH} outside optimal range (6.5–7.5). Adjust buffer. Each 0.5 unit deviation costs ~12% enzyme activity."})

    if dissolved_oxygen < 20:
        recs.append({"level": "warning", "text": f"Dissolved O₂ at {dissolved_oxygen}% is critically low. Increase aeration or agitation speed above 200 RPM."})

    if nutrient_conc < 12:
        recs.append({"level": "warning", "text": f"Nutrients at {nutrient_conc} g/L insufficient. Recommend fed-batch supplementation to maintain 15–25 g/L."})

    if not recs:
        recs.append({"level": "good", "text": f"All parameters optimal. Predicted yield {predicted_yield} U/mL is within high-performance band. Monitor every 4 hours."})

    result["recommendations"] = recs

    # ── Step 5: Overall Status ───────────────────────────────
    if contam_class == "sterile" and predicted_yield > 90:
        status = "excellent"
        status_text = "BATCH STATUS: EXCELLENT — PROCEED"
    elif contam_class != "sterile" or predicted_yield < 60:
        status = "critical"
        status_text = "BATCH STATUS: AT RISK — INTERVENTION REQUIRED"
    else:
        status = "marginal"
        status_text = "BATCH STATUS: MARGINAL — ADJUSTMENTS RECOMMENDED"

    result["status"] = {"level": status, "text": status_text}

    return JSONResponse(content=result)