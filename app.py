from flask import Flask, request, jsonify, render_template
import json
from torchvision import transforms
import torch.nn as nn
from torchvision import models
import numpy as np
from PIL import Image
import torch
import traceback
import os

app = Flask(__name__)


app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024  # 5 MB máximo

# ============================================
# CARGAR DATOS JSON
# ============================================
with open("hortalizas.json", "r", encoding="utf-8") as archivo:
    enfermedades = json.load(archivo)

with open("class_indices.json", "r", encoding="utf-8") as archivo:
    idx = json.load(archivo)

# ============================================
# TRANSFORMACIONES
# ============================================
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ============================================
# MODELO
# ============================================
class MobileNetV3Small(nn.Module):
    def __init__(self, num_classes=2, pretrained=False, freeze_features=True):
        super(MobileNetV3Small, self).__init__()
        
 
        if pretrained:
            self.backbone = models.mobilenet_v3_small(
                weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
            )
        else:
            self.backbone = models.mobilenet_v3_small(weights=None)
        
      
        if freeze_features:
            for param in self.backbone.features.parameters():
                param.requires_grad = False
        
    
        in_features = self.backbone.classifier[0].in_features
        
        self.backbone.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.Hardswish(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.Hardswish(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)

def load_model():
  
    model = MobileNetV3Small(num_classes=22, pretrained=False)
    
 
    if not os.path.exists('modelo_mobilenet.pth'):
        raise FileNotFoundError("No se encontró 'modelo_mobilenet.pth'. Asegúrate de subirlo al repo.")
    
    checkpoint = torch.load('modelo_mobilenet.pth', map_location="cpu")
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model



model = load_model()


# ============================================
# RUTAS
# ============================================
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=['POST'])
def predict():
    if 'imagen' not in request.files:
        return jsonify({"error": "No se encontró el archivo de imagen"}), 400
    
    archivo = request.files['imagen']
    if archivo.filename == '':
        return jsonify({"error": "No se seleccionó ningún archivo"}), 400
    
    try:
        # Procesar imagen desde memoria (más rápido)
        imagen = Image.open(archivo.stream).convert('RGB')
        x_tensor = transform(imagen).unsqueeze(0).to('cpu')
        
        with torch.no_grad():
            pred = model(x_tensor)
            probs = torch.softmax(pred, dim=1)[0].cpu().numpy()
        
        pred_idx = int(np.argmax(probs))
        pred_clase = idx[str(pred_idx)]
        info = enfermedades[pred_clase]
        
        return jsonify({
            "prediccion": pred_clase,
            "probabilidad": float(probs[pred_idx]),
            "tipo": info["tipo"],
            "descripcion": info["descripcion"],
            "causa": info["causa"],
            "transmision": info["transmision"],
            "sintomas": info["sintomas"],
            "prevencion": info["manejo_organico"]["prevencion"],
            "tratamiento": info["manejo_organico"]["tratamiento"],
            "costo": info["manejo_organico"]["costo"]
        })
    
    except Exception as e:
        traceback.print_exc()
        return jsonify({
            "exito": False,
            "error": f"Error al procesar la imagen: {str(e)}"
        }), 500

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8080)
