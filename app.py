from flask import Flask, render_template, request, jsonify
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

# --- KONFIGURASI ---
UPLOAD_FOLDER = 'static/uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# --- 1. LOAD MODEL (Format SavedModel Low-Level) ---
print("--- LOADING MODEL ---")
try:
    # Load model sebagai Generic Object
    loaded_model = tf.saved_model.load('my_model')
    
    # Ambil fungsi inferensi default (serving_default)
    # Ini pengganti .predict()
    inference_func = loaded_model.signatures["serving_default"]
    
    print("SUCCESS: Model berhasil dimuat dengan Signature!")
    print(f"Input Keys: {list(inference_func.structured_input_signature[1].keys())}")
    print(f"Output Keys: {list(inference_func.structured_outputs.keys())}")
except Exception as e:
    print(f"FATAL ERROR Load Model: {e}")

# --- 2. KELAS (LABEL) ---
class_names = [
    'Cassava Bacterial Blight (CBB)', 
    'Cassava Brown Streak Disease (CBSD)', 
    'Cassava Green Mottle (CGM)', 
    'Cassava Mosaic Disease (CMD)', 
    'Healthy'
]

def prepare_image(img_path):
    # Load gambar ukuran 224x224
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0  # Normalisasi
    img_array = np.expand_dims(img_array, axis=0)
    
    # Ubah ke Tensor (Wajib untuk model SavedModel)
    return tf.convert_to_tensor(img_array, dtype=tf.float32)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})

    if file:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)
        web_image_path = filepath.replace("\\", "/")

        print(f"\n--- MULAI PREDIKSI: {file.filename} ---")
        try:
            # 1. Proses Gambar
            input_tensor = prepare_image(filepath)

            # 2. Prediksi (Pakai Signature, BUKAN .predict)
            # Karena nama input di model bisa macam-macam, kita pakai argumen posisi atau dictionary
            # Biasanya kunci inputnya bernama 'keras_tensor' atau 'input_1'
            
            # Trik: Langsung panggil fungsi dengan input tensor
            prediction_dict = inference_func(input_tensor)
            
            # Ambil nilai output pertama (apapun nama kuncinya)
            prediction_tensor = list(prediction_dict.values())[0]
            
            # Ubah ke Numpy
            prediction = prediction_tensor.numpy()

            print("Raw Prediction:", prediction)

            # 3. Ambil Hasil
            predicted_class_index = np.argmax(prediction, axis=1)[0]
            predicted_class_name = class_names[predicted_class_index]
            confidence = float(np.max(prediction)) * 100
            
            print(f"Hasil: {predicted_class_name} ({confidence:.2f}%)")

            return jsonify({
                'prediction': predicted_class_name,
                'confidence': f"{confidence:.2f}%",
                'description': f"Terdeteksi penyakit: {predicted_class_name}",
                'image_url': web_image_path
            })
            
        except Exception as e:
            print(f"ERROR SAAT PREDIKSI: {e}")
            return jsonify({'error': str(e)})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
