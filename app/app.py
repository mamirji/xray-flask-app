from flask import Flask, render_template, request, jsonify
import time
import os
from xray_model import load_model, run_inference
from utils import allowed_file, save_file_securely
from explain import generate_heatmap
from dicom import load_dicom_image
from transform import preprocess_image
from PIL import Image

UPLOAD_FOLDER = "app/static_uploads"

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# --------- Load Model at Startup ---------
model = load_model()
print("Model loaded ✔")


@app.route("/", methods=["GET"])
def upload_page():
    return render_template("upload.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type"}), 400

    # Save file
    filepath = save_file_securely(file, app.config["UPLOAD_FOLDER"])

    # Determine file type
    if filepath.lower().endswith(".dcm"):
        img = load_dicom_image(filepath)
    else:
        img = Image.open(filepath).convert("L")  # grayscale

    # Preprocess
    t0 = time.time()
    img_tensor = preprocess_image(img)
    preprocess_time = time.time() - t0

    # Run prediction
    t1 = time.time()
    probs = run_inference(model, img_tensor)
    inference_time = time.time() - t1

    # Generate heatmap (first predicted class)
    heatmap_path = generate_heatmap(model, img_tensor, filepath)

    return render_template(
        "results.html",
        probs=probs,
        heatmap=heatmap_path,
        original=filepath,
        preprocess_time=f"{preprocess_time:.3f}s",
        inference_time=f"{inference_time:.3f}s"
    )


# ------------ JSON API -------------------
@app.route("/api/predict", methods=["POST"])
def api_predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type"}), 400

    filepath = save_file_securely(file, app.config["UPLOAD_FOLDER"])

    # Load image
    if filepath.endswith(".dcm"):
        img = load_dicom_image(filepath)
    else:
        img = Image.open(filepath).convert("L")

    # Preprocess
    t0 = time.time()
    img_tensor = preprocess_image(img)
    preprocess_time = time.time() - t0

    # Predict
    t1 = time.time()
    probs = run_inference(model, img_tensor)
    inference_time = time.time() - t1

    return jsonify({
        "predictions": probs,
        "preprocess_time": preprocess_time,
        "inference_time": inference_time
    })


if __name__ == "__main__":
    app.run(debug=True)
