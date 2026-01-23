# ============================================================================
# app.py - Aplicação Flask Principal (Versão com Auto-Delete)
# ============================================================================

from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import pickle
from pathlib import Path
import base64
from io import BytesIO
from PIL import Image
import os
from werkzeug.utils import secure_filename
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}

# Criar pasta de uploads se não existir
Path(app.config['UPLOAD_FOLDER']).mkdir(parents=True, exist_ok=True)

# ============================================================================
# CARREGAR MODELO E EXTRATOR (SEU CÓDIGO ORIGINAL MANTIDO)
# ============================================================================

class ExtractorFeaturesAvancadas:
    def __init__(self):
        self.lbp_points = 24
        self.lbp_radius = 3
        
    def extrair_features_cor(self, img):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        features = []
        for i in range(3):
            features.extend([
                np.mean(img[:, :, i]), np.std(img[:, :, i]),
                np.median(img[:, :, i]), np.percentile(img[:, :, i], 25),
                np.percentile(img[:, :, i], 75)
            ])
        for i in range(3):
            features.extend([np.mean(hsv[:, :, i]), np.std(hsv[:, :, i]), np.max(hsv[:, :, i]), np.min(hsv[:, :, i])])
        for i in range(3):
            features.extend([np.mean(lab[:, :, i]), np.std(lab[:, :, i])])
        hist_hue = cv2.calcHist([hsv], [0], None, [12], [0, 180])
        features.extend(hist_hue.flatten() / (hist_hue.sum() + 1e-7))
        mean_r, mean_g, mean_b = [np.mean(img[:, :, i]) for i in range(3)]
        features.extend([mean_r / (mean_g + 1e-7), mean_g / (mean_b + 1e-7), mean_b / (mean_r + 1e-7)])
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        features.extend([np.sum(gray < 50) / gray.size, np.sum(gray > 200) / gray.size])
        features.extend([np.var(hsv[:, :, 0]), np.mean(hsv[:, :, 2]), np.mean(hsv[:, :, 1]), np.std(gray)])
        return features

    def extrair_features_textura_glcm(self, gray):
        gray_norm = ((gray - gray.min()) / (gray.max() - gray.min() + 1e-7) * 255).astype(np.uint8)
        gray_reduced = (gray_norm / 16).astype(np.uint8)
        glcm = graycomatrix(gray_reduced, [1], [0, np.pi/4, np.pi/2, 3*np.pi/4], levels=16, symmetric=True, normed=True)
        return [
            np.mean(graycoprops(glcm, 'contrast')), np.mean(graycoprops(glcm, 'dissimilarity')),
            np.mean(graycoprops(glcm, 'homogeneity')), np.mean(graycoprops(glcm, 'energy')),
            np.mean(graycoprops(glcm, 'correlation')), np.std(graycoprops(glcm, 'contrast')),
            np.std(graycoprops(glcm, 'homogeneity')), np.std(graycoprops(glcm, 'energy'))
        ]

    def extrair_features_lbp(self, gray):
        lbp = local_binary_pattern(gray, self.lbp_points, self.lbp_radius, method='uniform')
        hist, _ = np.histogram(lbp.ravel(), bins=self.lbp_points + 2, range=(0, self.lbp_points + 2), density=True)
        return hist[:10].tolist()

    def extrair_features_edges(self, gray):
        edges = cv2.Canny(gray.astype(np.uint8), 50, 150)
        h, w = edges.shape
        features = [np.sum(edges > 0) / edges.size]
        quadrants = [edges[:h//2, :w//2], edges[:h//2, w//2:], edges[h//2:, :w//2], edges[h//2:, w//2:]]
        for q in quadrants: features.append(np.sum(q > 0) / q.size)
        features.append(np.std(edges))
        return features

    def extrair_features_regioes(self, img, hsv):
        h, w = img.shape[:2]
        regions = []
        for i in range(3):
            for j in range(3):
                regions.append(np.mean(hsv[i*h//3:(i+1)*h//3, j*w//3:(j+1)*w//3, 1]))
        return regions

    def extrair_features_completas(self, img):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        features = []
        features.extend(self.extrair_features_cor(img))
        features.extend(self.extrair_features_textura_glcm(gray))
        features.extend(self.extrair_features_lbp(gray))
        features.extend(self.extrair_features_edges(gray))
        features.extend(self.extrair_features_regioes(img, hsv))
        return np.array(features)

extrator = ExtractorFeaturesAvancadas()
modelo = None
try:
    modelo = keras.models.load_model('modelo_hibrido_final.h5')
    print("✓ Modelo carregado com sucesso!")
except Exception as e:
    print(f"⚠ Erro ao carregar modelo: {e}")

# ============================================================================
# FUNÇÕES AUXILIARES
# ============================================================================

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def get_frase_divertida(classe, confianca):
    import random
    if classe == 0: # Fresco
        frases = ["Fresquinho que só!", "Tá no ponto!", "Melhor impossível!"] if confianca > 90 else ["Tá fresco, mas coma logo!"]
    else: # Estragado
        frases = ["Pode jogar fora!", "Tá podre!", "Nem pensar em comer isso!"] if confianca > 90 else ["Melhor evitar, parece ruim."]
    return random.choice(frases)

def processar_imagem(img_path=None, img_array=None):
    if img_path:
        img = cv2.imread(img_path)
    elif img_array is not None:
        img = img_array
    else: return None
    
    if img is None: return None
    
    img_resized = cv2.resize(img, (128, 128))
    img_norm = img_resized.astype(np.float32) / 255.0
    features = extrator.extrair_features_completas(img_resized).reshape(1, -1)
    img_cnn = np.expand_dims(img_norm, axis=0)
    
    predicao = modelo.predict([features, img_cnn], verbose=0)
    classe = np.argmax(predicao)
    confianca = np.max(predicao) * 100
    
    return {
        'classe': 'fresh' if classe == 0 else 'rotten',
        'confianca': float(confianca),
        'prob_fresco': float(predicao[0][0] * 100),
        'frase': get_frase_divertida(classe, confianca)
    }

# ============================================================================
# ROTAS MODIFICADAS PARA EXCLUIR ARQUIVO
# ============================================================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analisar', methods=['POST'])
def analisar():
    if 'file' not in request.files: return jsonify({'error': 'Erro'}), 400
    file = request.files['file']
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            resultado = processar_imagem(img_path=filepath)
            if resultado:
                # Transforma a imagem em base64 ANTES de deletar
                with open(filepath, "rb") as f:
                    encoded_img = base64.b64encode(f.read()).decode('utf-8')
                resultado['imagem_url'] = f"data:image/jpeg;base64,{encoded_img}"
                return jsonify(resultado)
        finally:
            if os.path.exists(filepath):
                os.remove(filepath) # <--- DELETA AQUI
    return jsonify({'error': 'Erro'}), 400

@app.route('/analisar-camera', methods=['POST'])
def analisar_camera():
    data = request.get_json()
    try:
        image_data = data['image'].split(',')[1]
        image_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        resultado = processar_imagem(img_array=img)
        if resultado:
            # Na câmera não precisamos deletar arquivo pois nem salvamos no HD
            # apenas devolvemos o mesmo base64 que recebemos
            resultado['imagem_url'] = data['image']
            return jsonify(resultado)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
