from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image
import torch
import torchvision.transforms as transforms
import io

app = FastAPI()

# =========================
# KONFIGURASI
# =========================
CLASSES = ["apel", "jeruk", "pisang"]
MODEL_PATH = "custom_cnn.pt"


# =========================
# LOAD MODEL
# =========================
try:
    model = torch.jit.load(MODEL_PATH, map_location="cpu")
    model.eval()
    model_loaded = True
    load_error = ""
except Exception as e:
    model = None
    model_loaded = False
    load_error = str(e)


# =========================
# PREPROCESS GAMBAR
# =========================
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])


# =========================
# HALAMAN UTAMA
# =========================
@app.get("/", response_class=HTMLResponse)
def home():
    status = "Model buah siap digunakan" if model_loaded else "Model buah belum bisa dimuat"

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>AI Deteksi Buah</title>
        <style>
            * {{
                box-sizing: border-box;
            }}

            body {{
                margin: 0;
                font-family: Arial, sans-serif;
                min-height: 100vh;
                background: linear-gradient(135deg, #fceabb, #f8b500);
                display: flex;
                align-items: center;
                justify-content: center;
            }}

            .box {{
                background: rgba(255, 255, 255, 0.96);
                width: 500px;
                padding: 35px;
                border-radius: 25px;
                box-shadow: 0 15px 35px rgba(0,0,0,0.2);
                text-align: center;
            }}

            .icon {{
                font-size: 55px;
                margin-bottom: 10px;
            }}

            h1 {{
                color: #1f2d3d;
                margin: 5px 0;
                font-size: 32px;
            }}

            .subtitle {{
                color: #555;
                font-size: 15px;
                margin-bottom: 15px;
            }}

            .status {{
                display: inline-block;
                background: #e8f8ef;
                color: #1e8449;
                padding: 8px 14px;
                border-radius: 20px;
                font-size: 13px;
                margin-bottom: 20px;
            }}

            .upload-area {{
                border: 2px dashed #f39c12;
                border-radius: 18px;
                padding: 20px;
                background: #fffaf0;
                margin-bottom: 20px;
            }}

            input[type="file"] {{
                margin-bottom: 15px;
            }}

            button {{
                background: linear-gradient(135deg, #2ecc71, #27ae60);
                color: white;
                border: none;
                padding: 12px 25px;
                border-radius: 25px;
                cursor: pointer;
                font-size: 15px;
                font-weight: bold;
                transition: 0.2s;
            }}

            button:hover {{
                transform: scale(1.05);
                box-shadow: 0 6px 15px rgba(39,174,96,0.4);
            }}

            #preview {{
                margin-top: 20px;
                max-width: 260px;
                max-height: 230px;
                border-radius: 18px;
                display: none;
                box-shadow: 0 8px 20px rgba(0,0,0,0.18);
            }}

            #result {{
                margin-top: 25px;
                font-size: 18px;
                font-weight: bold;
                color: #2c3e50;
                line-height: 1.6;
            }}

            .buah {{
                display: inline-block;
                color: white;
                background: #27ae60;
                padding: 8px 22px;
                border-radius: 25px;
                font-size: 28px;
                margin: 8px 0;
            }}

            .warning {{
                color: #d35400;
                font-size: 13px;
                margin-top: 20px;
                background: #fff3cd;
                padding: 10px;
                border-radius: 12px;
            }}

            .footer {{
                margin-top: 18px;
                font-size: 12px;
                color: #777;
            }}
        </style>
    </head>

    <body>
        <div class="box">
            <div class="icon">🍎🍊🍌</div>

            <h1>AI Deteksi Buah</h1>
            <p class="subtitle">
                Upload gambar buah, lalu AI akan memprediksi jenis buahnya.
            </p>

            <p class="status">{status}</p>

            <div class="upload-area">
                <input type="file" id="fileInput" accept="image/*">
                <br>
                <button onclick="predictImage()">🔍 Prediksi Gambar</button>
            </div>

            <img id="preview">

            <div id="result"></div>

            <p class="warning">
                Catatan: hasil akan lebih akurat jika dataset setiap buah minimal 50 gambar.
            </p>

            <div class="footer">
                Praktikum Deep Learning - Web Deteksi Buah
            </div>
        </div>

        <script>
            const fileInput = document.getElementById("fileInput");
            const preview = document.getElementById("preview");
            const result = document.getElementById("result");

            fileInput.addEventListener("change", function() {{
                const file = fileInput.files[0];

                if (file) {{
                    preview.src = URL.createObjectURL(file);
                    preview.style.display = "inline-block";
                    result.innerHTML = "";
                }}
            }});

            async function predictImage() {{
                const file = fileInput.files[0];

                if (!file) {{
                    result.innerHTML = "⚠️ Pilih gambar dulu.";
                    return;
                }}

                const formData = new FormData();
                formData.append("file", file);

                result.innerHTML = "⏳ Sedang memprediksi...";

                const response = await fetch("/predict", {{
                    method: "POST",
                    body: formData
                }});

                const data = await response.json();

                if (data.error) {{
                    result.innerHTML = "⚠️ " + data.error;
                }} else {{
                    result.innerHTML = `
                        Hasil prediksi AI:<br>
                        <span class="buah">${{data.prediction}}</span><br>
                        Keyakinan: ${{data.confidence}}%
                    `;
                }}
            }}
        </script>
    </body>
    </html>
    """


# =========================
# PREDIKSI GAMBAR
# =========================
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not model_loaded:
        return JSONResponse({
            "error": "Model belum siap. Jalankan dulu python train_custom.py sampai file custom_cnn.pt muncul."
        })

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        image_tensor = transform(image).unsqueeze(0)

        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        hasil = CLASSES[predicted.item()]
        persen = round(confidence.item() * 100, 2)

        return JSONResponse({
            "filename": file.filename,
            "prediction": hasil,
            "confidence": persen
        })

    except Exception:
        return JSONResponse({
            "error": "Gambar tidak bisa diprediksi. Coba gunakan gambar JPG atau PNG lain."
        })