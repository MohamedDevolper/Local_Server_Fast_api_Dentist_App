from fastapi import FastAPI, File, UploadFile
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
import io

app = FastAPI()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===================== Medical Info Database =====================
DISEASE_INFO = {
    "Calculus": {
        "description": "Hardened plaque (tartar) that forms on teeth due to mineral deposits.",
        "treatment": "Requires professional dental cleaning (scaling) by a dentist.",
        "advice": "Brush twice daily, use floss, and schedule regular dental checkups.",
        "medication": "Antiseptic mouthwash to reduce bacterial accumulation."
    },
    "Caries": {
        "description": "Tooth decay caused by bacterial activity breaking down tooth enamel.",
        "treatment": "Professional treatment, such as fillings, crowns, or root canals.",
        "advice": "Reduce sugar intake and use fluoride-enriched toothpaste.",
        "medication": "Fluoride varnish or professional-grade desensitizing agents."
    },
    "Gingivitis": {
        "description": "A mild form of gum disease causing inflammation, redness, and swelling.",
        "treatment": "Professional cleaning and improved oral hygiene routine.",
        "advice": "Use a soft-bristled toothbrush and clean between teeth daily.",
        "medication": "Antibacterial mouth rinse (e.g., Chlorhexidine) as prescribed."
    },
    "Hypodontia": {
        "description": "A developmental condition characterized by the congenital absence of one or more teeth.",
        "treatment": "Orthodontic assessment, dental implants, or bridges.",
        "advice": "Consult a pediatric dentist or orthodontist early for a treatment plan.",
        "medication": "Not applicable (Requires structural intervention, not medication)."
    },
    "Ulcers": {
        "description": "Small, painful lesions (canker sores) that develop in the mouth or at the base of gums.",
        "treatment": "Usually heal on their own; topical treatments can speed healing.",
        "advice": "Avoid spicy, acidic, or rough-textured foods while healing.",
        "medication": "Over-the-counter topical analgesic gels or anti-inflammatory mouth rinses."
    }
}

# ===================== Load Model =====================
checkpoint = torch.load("efficientnet_oral_model.pth", map_location=device)
classes = checkpoint['classes']
num_classes = len(classes)

model = models.efficientnet_b0(pretrained=False)
in_features = model.classifier[1].in_features

model.classifier = nn.Sequential(
    nn.Dropout(0.4),
    nn.Linear(in_features, num_classes)
)

model.load_state_dict(checkpoint['model_state_dict'])
model.to(device)
model.eval()

# ===================== Transform =====================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ===================== Routes =====================
@app.get("/")
def home():
    return {"message": "Oral Disease Model API Running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Read image
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # Transform
    input_tensor = transform(image).unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        output = model(input_tensor)
        probs = torch.softmax(output, dim=1)
        conf, pred = torch.max(probs, 1)

    predicted_label = classes[pred.item()]
    
    # Get details
    details = DISEASE_INFO.get(predicted_label, {
        "description": "No detailed info available.",
        "treatment": "Please consult a dentist.",
        "advice": "Maintain good oral hygiene.",
        "medication": "Consult a professional."
    })

    return {
        "prediction": predicted_label,
        "confidence": float(conf.item()),
        "details": details
    }