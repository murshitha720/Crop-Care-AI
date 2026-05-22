from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import shutil
import os
import cv2
import base64
from predict import predict_image
from leaf_detection import extract_leaf
from database import init_db, save_prediction, get_history
from info import disease_info   # 🔥 NEW

app = FastAPI()

init_db()

templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ---------------- HOME ----------------
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("home.html", {"request": request})


# ---------------- NORMAL UPLOAD ----------------
@app.post("/predict_upload", response_class=HTMLResponse)
async def predict_upload(request: Request, file: UploadFile = File(...)):

    file_path = os.path.join(UPLOAD_FOLDER, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    class_name,disease, confidence = predict_image(file_path)
    save_prediction(file.filename, disease, confidence)
    # 🔥 Fetch disease information
    info = disease_info.get(class_name)

    return templates.TemplateResponse("result.html", {
        "request": request,
        "image_name": file.filename,
        "disease": disease,
        "confidence": confidence,
        "info": info
    })


# ---------------- LIVE CAMERA ----------------
@app.post("/predict_live", response_class=HTMLResponse)
async def predict_live(request: Request):

    form = await request.form()
    image_data = form["image"]

    # Remove base64 header
    image_data = image_data.split(",")[1]
    image_bytes = base64.b64decode(image_data)

    file_path = os.path.join(UPLOAD_FOLDER, "live_capture.jpg")

    # Save captured image
    with open(file_path, "wb") as f:
        f.write(image_bytes)

    # Leaf detection
    leaf = extract_leaf(file_path)

    if leaf is not None:
        cv2.imwrite(file_path, leaf)

    class_name,disease, confidence = predict_image(file_path)
    save_prediction("live_capture.jpg", disease, confidence)

    # 🔥 Fetch disease information
    info = disease_info.get(class_name)
    

    return templates.TemplateResponse("result.html", {
        "request": request,
        "image_name": "live_capture.jpg",
        "disease": disease,
        "confidence": confidence,
        "info": info
    })

@app.get("/prediction", response_class=HTMLResponse)
def prediction_page(request: Request):
    return templates.TemplateResponse("prediction.html", {"request": request})


@app.get("/garden", response_class=HTMLResponse)
def garden_page(request: Request):
    return templates.TemplateResponse("garden.html", {"request": request})


@app.get("/contact", response_class=HTMLResponse)
def contact_page(request: Request):
    return templates.TemplateResponse("contact.html", {"request": request})

@app.get("/history", response_class=HTMLResponse)
def history_page(request: Request):
    data = get_history()
    return templates.TemplateResponse("history.html",
        {"request": request, "data": data})
