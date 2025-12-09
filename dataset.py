
import os
from pathlib import Path
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import pandas as pd

class UltrasoundTrimesterDataset(Dataset):
    """Rows in CSV must include:
    patient_id,image_path,trimester,gestational_age_weeks,label,maternal_age,parity,prior_preterm,diabetes,hypertension,bmi,smoking
    label: 0 (no risk) or 1 (risk)
    trimester: 1,2,3
    """
    def __init__(self, csv_path, img_dir=None, transform=None, tabular_cols=None, simulate_missing=False):
        self.df = pd.read_csv(csv_path)
        self.img_dir = Path(img_dir) if img_dir else None
        self.transform = transform or T.Compose([T.Resize((256,256)), T.ToTensor()])
        # tabular columns to pick and their order
        self.tabular_cols = tabular_cols or ['gestational_age_weeks','maternal_age','parity','prior_preterm','diabetes','hypertension','bmi','smoking']
        self.simulate_missing = simulate_missing
        # Group by patient to easily form 3-trimester samples
        self.by_patient = self.df.groupby('patient_id')
        self.patients = list(self.by_patient.groups.keys())

    def __len__(self):
        return len(self.patients)

    def load_image(self, p):
        # p is a row
        img_path = p['image_path']
        if self.img_dir:
            img_path = self.img_dir / img_path
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img

    def get_tabular(self, row):
        vals = []
        for c in self.tabular_cols:
            vals.append(row.get(c, np.nan))
        arr = np.array(vals, dtype=np.float32)
        # simple nan handling here; in practice impute consistently
        nan_mask = np.isnan(arr)
        arr[nan_mask] = 0.0
        return torch.from_numpy(arr)

    def __getitem__(self, idx):
        patient_id = self.patients[idx]
        rows = self.by_patient.get_group(patient_id)
        # try to pick one representative image per trimester if available
        feats = {1: None, 2: None, 3: None}
        maternal = None
        label = 0
        for _, r in rows.iterrows():
            t = int(r['trimester'])
            if feats[t] is None:
                feats[t] = self.load_image(r)
                maternal = self.get_tabular(r)
                label = int(r['label'])
        # simulate missing by randomly dropping some trimesters during training if enabled
        if self.simulate_missing:
            # with 0.3 prob, drop a random trimester to encourage robustness
            import random
            for t in [1,2,3]:
                if random.random() < 0.2:
                    feats[t] = None
        # convert missing to zeros (the model will support learned placeholders too)
        for t in [1,2,3]:
            if feats[t] is None:
                feats[t] = torch.zeros(3,256,256)
        return {
            'patient_id': patient_id,
            'img_t1': feats[1],
            'img_t2': feats[2],
            'img_t3': feats[3],
            'maternal': maternal,
            'label': torch.tensor(label, dtype=torch.float32)
        })
