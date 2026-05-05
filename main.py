from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import base64

app = FastAPI(title="Camel Identification API")

# ============================================
# LOAD MODEL
# ============================================
print("📂 Loading Camel Identification Model...")
model = tf.keras.models.load_model("mobilenetv2_camel_finetuned_best.h5")
print("✅ Model loaded successfully!")

# ============================================
# IMAGE PREPROCESSING
# ============================================
def preprocess_image(image_bytes):
    """Preprocess image for the model"""
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((224, 224))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

# ============================================
# PREDICTION FUNCTION
# ============================================
def predict_camel(image_bytes):
    """Predict if image contains camel"""
    processed_image = preprocess_image(image_bytes)
    raw_score = model.predict(processed_image, verbose=0)[0][0]
    
    # Model outputs 0 for camel, 1 for not_camel (based on evaluation)
    is_camel = raw_score < 0.5
    confidence = (1 - raw_score) if is_camel else raw_score
    
    return {
        "is_camel": bool(is_camel),
        "prediction": "CAMEL" if is_camel else "NOT CAMEL",
        "confidence": float(confidence),
        "raw_score": float(raw_score)
    }

# ============================================
# API ENDPOINT (JSON)
# ============================================
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """API endpoint for camel identification (returns JSON)"""
    image_bytes = await file.read()
    result = predict_camel(image_bytes)
    return JSONResponse(content=result)

# ============================================
# WEB INTERFACE - HOME PAGE
# ============================================
@app.get("/", response_class=HTMLResponse)
async def home():
    return """
    <html>
    <head>
        <title>Camel Identification System</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                max-width: 800px;
                margin: 50px auto;
                padding: 20px;
                background-color: #f5f5f5;
            }
            .container {
                background: white;
                padding: 30px;
                border-radius: 10px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            }
            h1 {
                color: #2c3e50;
                text-align: center;
            }
            .upload-area {
                border: 2px dashed #f39c12;
                padding: 30px;
                text-align: center;
                margin: 20px 0;
                border-radius: 10px;
            }
            input[type="file"] {
                margin: 10px 0;
            }
            button {
                background-color: #f39c12;
                color: white;
                padding: 10px 20px;
                border: none;
                border-radius: 5px;
                cursor: pointer;
                font-size: 16px;
            }
            button:hover {
                background-color: #e67e22;
            }
            .api-link {
                text-align: center;
                margin-top: 20px;
            }
            a {
                color: #f39c12;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Camel Identification System</h1>
            <div class="upload-area">
                <h3>Upload Image to Identify</h3>
                <form action="/predict-web" method="post" enctype="multipart/form-data">
                    <input type="file" name="file" accept="image/*" required>
                    <br><br>
                    <button type="submit">🔍 Identify</button>
                </form>
            </div>
            <div class="api-link">
                <p>📡 <a href="/docs">API Documentation</a> - Test with /predict endpoint</p>
            </div>
        </div>
    </body>
    </html>
    """

# ============================================
# WEB INTERFACE - RESULT PAGE
# ============================================
@app.post("/predict-web", response_class=HTMLResponse)
async def predict_web(file: UploadFile = File(...)):
    """Web endpoint for camel identification (returns HTML page)"""
    
    image_bytes = await file.read()
    
    # Convert to base64 for preview
    encoded_image = base64.b64encode(image_bytes).decode("utf-8")
    image_src = f"data:image/jpeg;base64,{encoded_image}"
    
    # Predict
    result = predict_camel(image_bytes)
    
    # Determine color and emoji based on result
    if result['is_camel']:
        title_color = "green"
        emoji = "✅"
        status_text = "CAMEL DETECTED"
        confidence_color = "green"
    else:
        title_color = "red"
        emoji = "❌"
        status_text = "NOT CAMEL"
        confidence_color = "red"
    
    # Build HTML response
    result_html = f"""
    <html>
    <head>
        <title>Camel Identification Result</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                max-width: 800px;
                margin: 50px auto;
                padding: 20px;
                background-color: #f5f5f5;
            }}
            .container {{
                background: white;
                padding: 30px;
                border-radius: 10px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
                text-align: center;
            }}
            img {{
                max-width: 300px;
                border-radius: 10px;
                margin: 20px 0;
                border: 2px solid #ddd;
            }}
            .result-box {{
                margin: 20px 0;
                padding: 20px;
                background-color: #f8f9fa;
                border-radius: 10px;
            }}
            .prediction {{
                font-size: 24px;
                font-weight: bold;
                margin: 10px 0;
            }}
            .confidence {{
                font-size: 18px;
                margin: 10px 0;
            }}
            .raw-score {{
                font-size: 14px;
                color: #666;
                margin: 10px 0;
            }}
            button {{
                background-color: #f39c12;
                color: white;
                padding: 10px 20px;
                border: none;
                border-radius: 5px;
                cursor: pointer;
                font-size: 16px;
                margin-top: 20px;
            }}
            button:hover {{
                background-color: #e67e22;
            }}
            hr {{
                margin: 20px 0;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <h2>🔍 Camel Identification Result</h2>
            
            <img src="{image_src}" alt="Uploaded Image">
            
            <div class="result-box">
                <div class="prediction" style="color: {title_color};">
                    {emoji} {status_text}
                </div>
                <div class="confidence" style="color: {confidence_color};">
                    Confidence: {result['confidence']:.2%}
                </div>
                <div class="raw-score">
                    Raw Score: {result['raw_score']:.4f} (0=Camel, 1=Not Camel)
                </div>
            </div>
            
            <hr>
            
            
            <button onclick="window.location.href='/'">📤 Upload Another Image</button>
        </div>
    </body>
    </html>
    """
    
    return result_html

# ============================================
# HEALTH CHECK ENDPOINT
# ============================================
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return JSONResponse(content={"status": "healthy", "model_loaded": True})

# ============================================
# RUNNING THE APP
# ============================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8004, reload=True)