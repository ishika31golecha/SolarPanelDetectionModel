from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import tensorflow as tf
import numpy as np
from PIL import Image
import io
 
# ---------------------------------------------------
# Create FastAPI App
# ---------------------------------------------------
app = FastAPI(title="Solar Panel Detection API")

# ---------------------------------------------------
# Enable CORS
# ---------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------
# Load TensorFlow SavedModel
# ---------------------------------------------------
model = tf.saved_model.load("solar_classifier_tf10")
infer = model.signatures["serve"]  # inference function

# ---------------------------------------------------
# Preprocess Image
# ---------------------------------------------------
def preprocess(image):
    image = image.resize((224, 224))                # resize
    image = np.array(image, dtype=np.float32) / 255.0
    image = np.expand_dims(image, axis=0)           # add batch dim
    return image

# ---------------------------------------------------
# Prediction Endpoint
# ---------------------------------------------------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Read image file
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    # Preprocess
    x = preprocess(image)
    x_tensor = tf.constant(x)

    # Run through model
    output_dict = infer(x_tensor)

    # Get output tensor name dynamically
    output_key = list(output_dict.keys())[0]
    prediction = output_dict[output_key].numpy()[0][0]

    result = bool(prediction > 0.5)

    return {
        "solar_panel": result,
        "confidence": float(prediction)
    }

# ---------------------------------------------------
# Run App on PORT 9000 (IMPORTANT!)
# ---------------------------------------------------
if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=9000, reload=True)
