
import torch, os, random, numpy as np
from torch.utils.data import DataLoader
from dataset import UltrasoundTrimesterDataset
from model import FusionClassifier
from sklearn.metrics import roc_auc_score, accuracy_score
import torch.nn as nn
import torch.optim as optim

# --- CONFIG ---
CSV_PATH = 'data/metadata.csv'  # edit to your csv
IMG_DIR = 'data/images'         # edit to your images folder
BATCH = 8
EPOCHS = 20
LR = 2e-4
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def collate_fn(batch):
    # stack tensors
    img1 = torch.stack([b['img_t1'] for b in batch])
    img2 = torch.stack([b['img_t2'] for b in batch])
    img3 = torch.stack([b['img_t3'] for b in batch])
    mat = torch.stack([b['maternal'] for b in batch])
    labels = torch.stack([b['label'] for b in batch])
    return img1, img2, img3, mat, labels

def main():
    ds = UltrasoundTrimesterDataset(CSV_PATH, IMG_DIR, simulate_missing=True)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True, collate_fn=collate_fn, num_workers=4)
    model = FusionClassifier(encoder_out=256, maternal_dim=len(ds.tabular_cols), use_shared_encoder=True)
    model = model.to(DEVICE)
    criterion = nn.BCELoss()
    opt = optim.AdamW(model.parameters(), lr=LR)
    for epoch in range(EPOCHS):
        model.train()
        losses = []
        for img1,img2,img3,mat,labels in loader:
            img1 = img1.to(DEVICE); img2 = img2.to(DEVICE); img3 = img3.to(DEVICE)
            mat = mat.to(DEVICE); labels = labels.to(DEVICE)
            opt.zero_grad()
            probs = model(img1,img2,img3,mat)
            loss = criterion(probs, labels)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print(f"Epoch {epoch} - loss {np.mean(losses):.4f}")
        # optionally run a quick eval on a held-out split
    torch.save(model.state_dict(), 'fusion_model.pt')

if __name__ == '__main__':
    main()
