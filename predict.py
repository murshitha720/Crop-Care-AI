import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
import os

# ---------------- LOAD MODEL ---------------- #

model = load_model("models/plant_disease_model.h5")

# ---------------- CLASS NAMES ---------------- #

class_names = [
    'Apple___Apple_scab',
    'Apple___Black_rot',
    'Apple___Cedar_apple_rust',
    'Apple___healthy',
    'Blueberry___healthy',
    'Cherry_(including_sour)___Powdery_mildew',
    'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
    'Corn_(maize)___Common_rust_',
    'Corn_(maize)___Northern_Leaf_Blight',
    'Corn_(maize)___healthy',
    'Grape___Black_rot',
    'Grape___Esca_(Black_Measles)',
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
    'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)',
    'Peach___Bacterial_spot',
    'Peach___healthy',
    'Pepper,_bell___Bacterial_spot',
    'Pepper,_bell___healthy',
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
    'Raspberry___healthy',
    'Soybean___healthy',
    'Squash___Powdery_mildew',
    'Strawberry___Leaf_scorch',
    'Strawberry___healthy',
    'Tomato___Bacterial_spot',
    'Tomato___Early_blight',
    'Tomato___Late_blight',
    'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]

# ---------------- CLEAN DISPLAY NAMES ---------------- #

display_names = {
    'Apple___Apple_scab': 'Apple - Apple Scab',
    'Apple___Black_rot': 'Apple - Black Rot',
    'Apple___Cedar_apple_rust': 'Apple - Cedar Apple Rust',
    'Apple___healthy': 'Apple - Healthy',

    'Blueberry___healthy': 'Blueberry - Healthy',

    'Cherry_(including_sour)___Powdery_mildew': 'Cherry - Powdery Mildew',
    'Cherry_(including_sour)___healthy': 'Cherry - Healthy',

    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot': 'Corn - Cercospora Leaf Spot',
    'Corn_(maize)___Common_rust_': 'Corn - Common Rust',
    'Corn_(maize)___Northern_Leaf_Blight': 'Corn - Northern Leaf Blight',
    'Corn_(maize)___healthy': 'Corn - Healthy',

    'Grape___Black_rot': 'Grape - Black Rot',
    'Grape___Esca_(Black_Measles)': 'Grape - Esca (Black Measles)',
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': 'Grape - Leaf Blight',
    'Grape___healthy': 'Grape - Healthy',

    'Orange___Haunglongbing_(Citrus_greening)': 'Orange - Citrus Greening',

    'Peach___Bacterial_spot': 'Peach - Bacterial Spot',
    'Peach___healthy': 'Peach - Healthy',

    'Pepper,_bell___Bacterial_spot': 'Bell Pepper - Bacterial Spot',
    'Pepper,_bell___healthy': 'Bell Pepper - Healthy',

    'Potato___Early_blight': 'Potato - Early Blight',
    'Potato___Late_blight': 'Potato - Late Blight',
    'Potato___healthy': 'Potato - Healthy',

    'Raspberry___healthy': 'Raspberry - Healthy',

    'Soybean___healthy': 'Soybean - Healthy',

    'Squash___Powdery_mildew': 'Squash - Powdery Mildew',

    'Strawberry___Leaf_scorch': 'Strawberry - Leaf Scorch',
    'Strawberry___healthy': 'Strawberry - Healthy',

    'Tomato___Bacterial_spot': 'Tomato - Bacterial Spot',
    'Tomato___Early_blight': 'Tomato - Early Blight',
    'Tomato___Late_blight': 'Tomato - Late Blight',
    'Tomato___Leaf_Mold': 'Tomato - Leaf Mold',
    'Tomato___Septoria_leaf_spot': 'Tomato - Septoria Leaf Spot',
    'Tomato___Spider_mites Two-spotted_spider_mite': 'Tomato - Spider Mites',
    'Tomato___Target_Spot': 'Tomato - Target Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': 'Tomato - Yellow Leaf Curl Virus',
    'Tomato___Tomato_mosaic_virus': 'Tomato - Mosaic Virus',
    'Tomato___healthy': 'Tomato - Healthy'
}

# ---------------- PREDICTION FUNCTION ---------------- #

def predict_image(img_path):

    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    predictions = model.predict(img_array)
    predicted_index = np.argmax(predictions)
    confidence = round(float(np.max(predictions)) * 100, 2)

    class_name = class_names[predicted_index]
    disease_name = display_names.get(class_name, class_name)

    return class_name,disease_name, confidence