from flask import Flask, render_template, request, jsonify
import os
import base64
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
from io import BytesIO
from PIL import Image

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"

# Load Model
model = load_model("model/skin_disease_model.h5")
class_labels = sorted(os.listdir("SkinDisease/train"))  # Make sure this folder exists

def predict_skin_disease(img):
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array)
    predicted_class = np.argmax(prediction)
    return class_labels[predicted_class] if predicted_class < len(class_labels) else "Unknown"
@app.route("/")
def home():
    return render_template("home.html")

@app.route("/index")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        if "file" not in request.files:
            return "No file part"
        file = request.files["file"]
        if file.filename == "":
            return "No selected file"
        if file:
            file_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(file_path)
            img = image.load_img(file_path, target_size=(128, 128))
            prediction = predict_skin_disease(img)
            return render_template("result.html", image=file_path, prediction=prediction)
    return render_template("upload.html")

@app.route("/camera")
def camera():
    return render_template("camera.html")

@app.route("/diseases/<name>")
def disease_page(name):
    try:
        return render_template(f"diseases/{name}.html")
    except:
        return "Page not found", 404

@app.route('/doctors')
def doctor():
    return render_template('doctors.html')

@app.route("/predict_camera", methods=["POST"])
def predict_camera():
    try:
        data = request.json
        img_data = data["image"].split(",")[1]  # Extract Base64 Image Data
        img = Image.open(BytesIO(base64.b64decode(img_data)))

        # ✅ Convert RGBA or grayscale to RGB
        img = img.convert("RGB") 

        # ✅ Resize to match model input size
        img = img.resize((128, 128))

        # ✅ Predict
        prediction = predict_skin_disease(img)
        return jsonify({"prediction": prediction})

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    if not os.path.exists(app.config["UPLOAD_FOLDER"]):
        os.makedirs(app.config["UPLOAD_FOLDER"])
    app.run(debug=True)
