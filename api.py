
# FastAPI skeleton - run with: uvicorn api:app --reload --port 8000
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from PIL import Image
import io
import torch
from model import FusionClassifier
import torchvision.transforms as T
import base64
import numpy as np

app = FastAPI()
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
transform = T.Compose([T.Resize((256,256)), T.ToTensor()])
# load model (ensure path correct)
model = FusionClassifier(encoder_out=256, maternal_dim=8, use_shared_encoder=True)
model.load_state_dict(torch.load('fusion_model.pt', map_location=DEVICE))
model.to(DEVICE); model.eval()

def preprocess_image_bytes(data):
    img = Image.open(io.BytesIO(data)).convert('RGB')
    return transform(img).unsqueeze(0)

@app.post('/predict')
async def predict(file: UploadFile = File(...), gestational_age_weeks: int = Form(...), maternal_age: int = Form(...),
                  parity: int = Form(0), prior_preterm: int = Form(0), diabetes: int = Form(0), hypertension: int = Form(0),
                  bmi: float = Form(0.0), smoking: int = Form(0)):
    data = await file.read()
    img_t = preprocess_image_bytes(data).to(DEVICE)
    # prepare dummy tensors for other trimesters (zeros) - model trained with missing patterns will handle
    img1 = img2 = img3 = torch.zeros_like(img_t)
    # depending on trimester, you could place img_t into the correct slot - here we accept single image in T1 slot for simplicity
    img1 = img_t
    maternal = torch.tensor([gestational_age_weeks, maternal_age, parity, prior_preterm, diabetes, hypertension, bmi, smoking], dtype=torch.float32).unsqueeze(0).to(DEVICE)
    prob = model(img1,img2,img3,maternal).item()
    # return minimal response; you can extend with Grad-CAM and SHAP outputs
    return JSONResponse({'risk_percent': round(prob*100,2), 'label': 'Risk' if prob>0.5 else 'No Risk'})
