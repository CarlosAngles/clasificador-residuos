# ====================================================
# FLASK + SUBIDA DE IMÁGENES + MODELO CNN DE CLASIFICACIÓN DE RESIDUOS
# ====================================================
from flask import Flask, render_template_string, request, jsonify, send_file
import cv2
import torch
import torch.nn as nn
from torchvision.models import densenet121
from torchvision import transforms
import os
import numpy as np
import io
from PIL import Image
import base64

# ====================================================
# 1. CONFIGURACIÓN DEL MODELO
# ====================================================
DEVICE = torch.device("cpu")
MODEL_PATH = "best_model.pth"  # cambia ruta si está en otra carpeta

# Ajusta esta lista según las clases detectadas en tu dataset
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
NUM_CLASSES = len(CLASSES)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Modelo no encontrado en: {os.path.abspath(MODEL_PATH)}")

# ====================================================
# 2. CARGAR MODELO ENTRENADO
# ====================================================
def load_trained_model(model_path, num_classes, device):
    print("Cargando modelo DenseNet121 entrenado...")
    model = densenet121(weights=None)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    print("✅ Modelo cargado correctamente.")
    return model

model = load_trained_model(MODEL_PATH, NUM_CLASSES, DEVICE)

# ====================================================
# 3. TRANSFORMACIONES PARA LA IMAGEN
# ====================================================
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Colores para etiquetas (por clase)
COLORS = {
    "cardboard": (255, 255, 0),    # Amarillo
    "glass": (0, 255, 255),        # Cyan
    "metal": (255, 0, 0),          # Rojo
    "paper": (0, 255, 0),          # Verde
    "plastic": (0, 128, 255),      # Azul
    "trash": (255, 255, 255)       # Blanco
}
COLOR_FAILED = (128, 128, 128)     # Gris

# ====================================================
# 4. FUNCIONES DE CLASIFICACIÓN
# ====================================================
def classify_image(image_array):
    """Clasifica una imagen y devuelve el resultado"""
    try:
        # Preprocesar la imagen
        img_tensor = transform(image_array).unsqueeze(0).to(DEVICE)
        
        # Inferencia
        with torch.no_grad():
            outputs = model(img_tensor)
            probs = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probs, 1)
            confidence = confidence.item()
            label = CLASSES[predicted.item()]
            
        # Obtener todas las probabilidades
        all_probs = probs.cpu().numpy()[0]
        probabilities = {CLASSES[i]: float(all_probs[i]) for i in range(len(CLASSES))}
        
        return {
            "success": True,
            "label": label,
            "confidence": confidence,
            "probabilities": probabilities,
            "is_reliable": confidence > 0.6
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }

def create_result_image(image_array, result):
    """Crea una imagen con los resultados superpuestos"""
    try:
        # Crear copia de la imagen original
        display_image = image_array.copy()
        
        # Redimensionar para mostrar (manteniendo aspecto)
        h, w = display_image.shape[:2]
        max_size = 600
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            display_image = cv2.resize(display_image, (new_w, new_h))
        else:
            new_w, new_h = w, h
        
        # Crear imagen de fondo para resultados
        result_height = 150
        final_image = np.zeros((new_h + result_height, new_w, 3), dtype=np.uint8)
        final_image[result_height:result_height + new_h, :new_w] = display_image
        
        # Dibujar área de resultados
        if result["success"] and result["is_reliable"]:
            color = COLORS.get(result["label"], (255, 255, 255))
            status = "CONFIANZA ALTA"
            text_color = (0, 0, 0)
        elif result["success"]:
            color = COLOR_FAILED
            status = "CONFIANZA BAJA"
            text_color = (255, 255, 255)
        else:
            color = (0, 0, 255)  # Rojo para error
            status = "ERROR"
            text_color = (255, 255, 255)
        
        # Fondo del resultado
        cv2.rectangle(final_image, (0, 0), (new_w, result_height), color, -1)
        cv2.rectangle(final_image, (0, 0), (new_w, result_height), (255, 255, 255), 2)
        
        # Texto del resultado
        if result["success"]:
            label_text = f"CLASIFICACIÓN: {result['label'].upper()}"
            confidence_text = f"CONFIANZA: {result['confidence']:.2f}"
        else:
            label_text = "ERROR EN CLASIFICACIÓN"
            confidence_text = result.get("error", "Error desconocido")
        
        # Posiciones del texto
        cv2.putText(final_image, label_text, (20, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, text_color, 2)
        cv2.putText(final_image, confidence_text, (20, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 1)
        cv2.putText(final_image, status, (20, 100), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
        
        # Barra de confianza
        if result["success"]:
            bar_width = int((new_w - 40) * result["confidence"])
            cv2.rectangle(final_image, (20, 120), (new_w - 20, 135), (100, 100, 100), -1)
            cv2.rectangle(final_image, (20, 120), (20 + bar_width, 135), text_color, -1)
        
        return final_image
        
    except Exception as e:
        print(f"Error creando imagen de resultado: {e}")
        return image_array

# ====================================================
# 5. APLICACIÓN FLASK
# ====================================================
app = Flask(__name__)

# Configuración para subida de archivos
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

@app.route('/')
def index():
    return render_template_string('''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Clasificador de Residuos ♻️</title>
        <meta charset="UTF-8">
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }
            
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                padding: 20px;
                color: #333;
            }
            
            .container {
                max-width: 900px;
                margin: 0 auto;
                background: white;
                border-radius: 20px;
                box-shadow: 0 20px 40px rgba(0,0,0,0.1);
                overflow: hidden;
            }
            
            .header {
                background: linear-gradient(135deg, #2c3e50, #3498db);
                color: white;
                padding: 30px;
                text-align: center;
            }
            
            .header h1 {
                font-size: 2.5em;
                margin-bottom: 10px;
            }
            
            .header p {
                font-size: 1.1em;
                opacity: 0.9;
            }
            
            .content {
                padding: 40px;
            }
            
            .upload-section {
                border: 3px dashed #3498db;
                border-radius: 15px;
                padding: 40px;
                text-align: center;
                margin-bottom: 30px;
                background: #f8f9fa;
                transition: all 0.3s ease;
            }
            
            .upload-section:hover {
                border-color: #2980b9;
                background: #e8f4fc;
            }
            
            .upload-icon {
                font-size: 4em;
                color: #3498db;
                margin-bottom: 20px;
            }
            
            .file-input {
                display: none;
            }
            
            .upload-btn {
                background: linear-gradient(135deg, #3498db, #2980b9);
                color: white;
                border: none;
                padding: 15px 30px;
                border-radius: 50px;
                font-size: 1.1em;
                cursor: pointer;
                transition: all 0.3s ease;
                margin: 10px;
            }
            
            .upload-btn:hover {
                transform: translateY(-2px);
                box-shadow: 0 10px 20px rgba(52, 152, 219, 0.3);
            }
            
            .camera-btn {
                background: linear-gradient(135deg, #e74c3c, #c0392b);
            }
            
            .camera-btn:hover {
                box-shadow: 0 10px 20px rgba(231, 76, 60, 0.3);
            }
            
            .preview-section {
                text-align: center;
                margin: 30px 0;
            }
            
            #imagePreview {
                max-width: 100%;
                max-height: 400px;
                border-radius: 10px;
                box-shadow: 0 10px 20px rgba(0,0,0,0.2);
                display: none;
            }
            
            .result-section {
                background: #f8f9fa;
                border-radius: 15px;
                padding: 25px;
                margin-top: 20px;
                display: none;
            }
            
            .result-card {
                background: white;
                border-radius: 10px;
                padding: 20px;
                box-shadow: 0 5px 15px rgba(0,0,0,0.1);
                margin-bottom: 15px;
            }
            
            .confidence-bar {
                background: #ecf0f1;
                border-radius: 10px;
                height: 20px;
                margin: 10px 0;
                overflow: hidden;
            }
            
            .confidence-fill {
                height: 100%;
                border-radius: 10px;
                transition: width 0.5s ease;
            }
            
            .class-item {
                display: flex;
                justify-content: space-between;
                align-items: center;
                padding: 8px 0;
                border-bottom: 1px solid #ecf0f1;
            }
            
            .class-item:last-child {
                border-bottom: none;
            }
            
            .reliable {
                border-left: 5px solid #2ecc71;
            }
            
            .unreliable {
                border-left: 5px solid #e74c3c;
            }
            
            .loading {
                display: none;
                text-align: center;
                padding: 20px;
            }
            
            .spinner {
                border: 5px solid #f3f3f3;
                border-top: 5px solid #3498db;
                border-radius: 50%;
                width: 50px;
                height: 50px;
                animation: spin 1s linear infinite;
                margin: 0 auto 20px;
            }
            
            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
            
            .file-info {
                margin-top: 10px;
                color: #7f8c8d;
                font-size: 0.9em;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>♻️ Clasificador de Residuos</h1>
                <p>Sube una imagen de un residuo y nuestro modelo de IA lo clasificará automáticamente</p>
            </div>
            
            <div class="content">
                <div class="upload-section">
                    <div class="upload-icon">📁</div>
                    <h2>Sube una imagen</h2>
                    <p>Formatos soportados: JPG, PNG, JPEG (Máx. 16MB)</p>
                    
                    <input type="file" id="fileInput" class="file-input" accept="image/*">
                    <button class="upload-btn" onclick="document.getElementById('fileInput').click()">
                        📸 Seleccionar Imagen
                    </button>
                    
                    <div class="file-info" id="fileInfo"></div>
                </div>
                
                <div class="preview-section">
                    <img id="imagePreview" alt="Vista previa">
                </div>
                
                <div class="loading" id="loading">
                    <div class="spinner"></div>
                    <p>Clasificando imagen...</p>
                </div>
                
                <div class="result-section" id="resultSection">
                    <h2>🎯 Resultado de la Clasificación</h2>
                    <div id="resultContent"></div>
                </div>
            </div>
        </div>

        <script>
            const fileInput = document.getElementById('fileInput');
            const imagePreview = document.getElementById('imagePreview');
            const fileInfo = document.getElementById('fileInfo');
            const loading = document.getElementById('loading');
            const resultSection = document.getElementById('resultSection');
            const resultContent = document.getElementById('resultContent');
            
            fileInput.addEventListener('change', function(e) {
                const file = e.target.files[0];
                if (file) {
                    // Mostrar información del archivo
                    fileInfo.textContent = `Archivo: ${file.name} (${(file.size / 1024 / 1024).toFixed(2)} MB)`;
                    
                    // Mostrar vista previa
                    const reader = new FileReader();
                    reader.onload = function(e) {
                        imagePreview.src = e.target.result;
                        imagePreview.style.display = 'block';
                        
                        // Clasificar automáticamente
                        classifyImage(file);
                    }
                    reader.readAsDataURL(file);
                }
            });
            
            function classifyImage(file) {
                loading.style.display = 'block';
                resultSection.style.display = 'none';
                
                const formData = new FormData();
                formData.append('image', file);
                
                fetch('/classify', {
                    method: 'POST',
                    body: formData
                })
                .then(response => response.json())
                .then(data => {
                    loading.style.display = 'none';
                    displayResults(data);
                })
                .catch(error => {
                    loading.style.display = 'none';
                    resultContent.innerHTML = `
                        <div class="result-card unreliable">
                            <h3>❌ Error</h3>
                            <p>No se pudo clasificar la imagen: ${error}</p>
                        </div>
                    `;
                    resultSection.style.display = 'block';
                });
            }
            
            function displayResults(data) {
                if (data.success) {
                    // Mostrar imagen con resultados
                    imagePreview.src = 'data:image/jpeg;base64,' + data.result_image;
                    
                    // Mostrar resultados detallados
                    let html = `
                        <div class="result-card ${data.is_reliable ? 'reliable' : 'unreliable'}">
                            <h3>${data.is_reliable ? '✅ CLASIFICACIÓN CONFIABLE' : '⚠️ CLASIFICACIÓN NO CONFIABLE'}</h3>
                            <p><strong>Tipo de residuo:</strong> ${data.label.toUpperCase()}</p>
                            <p><strong>Confianza:</strong> ${(data.confidence * 100).toFixed(1)}%</p>
                            
                            <div class="confidence-bar">
                                <div class="confidence-fill" style="width: ${data.confidence * 100}%; 
                                    background: ${data.is_reliable ? '#2ecc71' : '#e74c3c'};">
                                </div>
                            </div>
                        </div>
                        
                        <div class="result-card">
                            <h3>📊 Probabilidades por Clase</h3>
                    `;
                    
                    // Ordenar por probabilidad
                    const sortedProbs = Object.entries(data.probabilities)
                        .sort((a, b) => b[1] - a[1]);
                    
                    sortedProbs.forEach(([className, prob]) => {
                        const isTop = className === data.label;
                        html += `
                            <div class="class-item ${isTop ? 'reliable' : ''}">
                                <span>${className.toUpperCase()}</span>
                                <span>${(prob * 100).toFixed(1)}%</span>
                            </div>
                        `;
                    });
                    
                    html += `</div>`;
                    resultContent.innerHTML = html;
                } else {
                    resultContent.innerHTML = `
                        <div class="result-card unreliable">
                            <h3>❌ Error en la clasificación</h3>
                            <p>${data.error}</p>
                        </div>
                    `;
                }
                
                resultSection.style.display = 'block';
            }
        </script>
    </body>
    </html>
    ''')

@app.route('/classify', methods=['POST'])
def classify_image_route():
    """Endpoint para clasificar imágenes subidas"""
    try:
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': 'No se proporcionó imagen'})
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No se seleccionó archivo'})
        
        # Leer y convertir imagen
        image_bytes = file.read()
        image_array = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({'success': False, 'error': 'No se pudo decodificar la imagen'})
        
        # Clasificar imagen
        result = classify_image(image)
        
        # Crear imagen con resultados
        result_image = create_result_image(image, result)
        
        # Convertir a base64 para enviar al frontend
        _, buffer = cv2.imencode('.jpg', result_image)
        result_image_b64 = base64.b64encode(buffer).decode('utf-8')
        
        # Agregar imagen al resultado
        result['result_image'] = result_image_b64
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/demo')
def demo():
    """Página de demostración con imágenes de ejemplo"""
    return "Página de demostración - Próximamente"

# ====================================================
# 6. EJECUCIÓN
# ====================================================
if __name__ == '__main__':
    print("🌍 Iniciando servidor Flask...")
    print("Abre tu navegador en: http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)