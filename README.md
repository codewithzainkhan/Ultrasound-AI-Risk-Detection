
# Ultrasound AI Risk Detection - Project Scaffold
Contains a PyTorch-based training skeleton, dataset loader, model, explainability utilities (Grad-CAM + SHAP hooks), and a FastAPI inference server skeleton.

**Files:**
- dataset.py : Dataset and dataloader (image + maternal tabular)
- model.py : Multi-input fusion model (per-trimester encoders + maternal MLP + fusion head)
- train.py : Training script with missing-trimester simulation and evaluation
- explain.py : Grad-CAM explanation and SHAP integration sketch
- api.py : FastAPI server skeleton for inference
- requirements.txt : Python packages required
- utils.py : helper functions (preprocessing, metrics, calibration)

**Usage notes:**
- This scaffold assumes you have PyTorch, torchvision, FastAPI, uvicorn, opencv-python, python-docx (if needed) and shap installed.
- Edit dataset paths and hyperparameters in train.py before running.
