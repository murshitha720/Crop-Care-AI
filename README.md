# 🌱 Crop Care AI – Plant Disease Detection

An AI-powered web application that detects plant leaf diseases using Deep Learning.

---

## 🚀 Problem Statement

Farmers struggle to identify plant diseases at early stages.
Manual inspection is time-consuming and inaccurate.

---

## 💡 Solution

Crop Care AI uses a trained CNN model to:

* 📷 Accept leaf image
* 🤖 Predict disease class
* 📊 Show confidence score
* 🌿 Display disease details & solution

---

## 🧠 Model Details

* Model Type: Convolutional Neural Network (CNN)
* Total Classes: 38
* Framework: TensorFlow / Keras
* Image Size: 224x224
* Accuracy: ~95%

---

## 🛠 Tech Stack

* Python
* FastAPI
* TensorFlow
* NumPy
* Pillow
* HTML / CSS / Bootstrap

---

## 📂 Project Structure

CropCareAI/
│
├── main.py
├── predict.py
├── info.py
├── model/
│   └── plant_disease_model_v2.h5
├── templates/
├── static/
├── requirements.txt
└── README.md

---

## ⚙ Installation & Setup

### 1️⃣ Clone the repository

git clone <your-repo-link>

cd CropCareAI

---

### 2️⃣ Create Virtual Environment (Recommended)

python -m venv venv

venv\Scripts\activate

---

### 3️⃣ Install Dependencies

pip install -r requirements.txt

---

### 4️⃣ Run FastAPI Server

uvicorn main:app --reload

---

## 🌍 Access Application

Open browser:

http://127.0.0.1:8000

---

## 📊 How Prediction Works

1. Image resized to 224x224
2. Normalized (pixel / 255)
3. Passed into trained CNN model
4. Softmax output gives probability
5. Highest probability = predicted class
6. Confidence = max probability × 100

---

## 🔥 Features

✔ Real-time disease prediction
✔ Confidence score display
✔ Clean UI
✔ Supports 38 crop disease classes
✔ FastAPI backend

---

## 🚫 Important Note

Dataset folder is NOT required to run the project.
Only the trained .h5 model file is needed.

---

## 👨‍💻 Developed By

M.Murshitha Sheerin
Computer Science Engineer

---

## 🌾 Future Improvements

* Mobile app integration
* Live camera detection
* Multi-language support
* Cloud deployment

---

✨ Thank you for reviewing Crop Care AI!
