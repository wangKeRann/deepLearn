import glob
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from config import *
from model import NetworkFlowModel 
from dataset import FaultDiagnosisDataset
def train_model():
    print("Initializing Chronological Data Split...")
    search_path = os.path.join(PROCESSED_DIR, "*.npz")
    all_files = glob.glob(search_path)
    if len(all_files) == 0:
        print(f"❌ Error: No .npz files found in {PROCESSED_DIR}")
        return
    print(f"📂 Found {len(all_files)} files. Slicing them into Train/Val sets...")
    train_ds = FaultDiagnosisDataset(all_files, mode='train')
    val_ds = FaultDiagnosisDataset(all_files, mode='val')
    if len(train_ds) == 0 or len(val_ds) == 0:
        print("❌ Error: Training or validation sets are empty!")
        return
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    print(f"✅ Data Ready: Train Samples {len(train_ds)}, Val Samples {len(val_ds)}")
    model = NetworkFlowModel(num_classes=NUM_CLASSES).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    best_val_acc = 0.0
    for epoch in range(EPOCHS):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{EPOCHS}]")
        for vib, cur, audio, temp, labels in loop:
            vib, cur, audio, temp, labels = vib.to(DEVICE), cur.to(DEVICE), audio.to(DEVICE), temp.to(DEVICE), labels.to(DEVICE).long()
            logits_main, logits_v, logits_c, logits_a = model(vib, cur, audio, temp)
            loss_main = criterion(logits_main, labels)
            loss_v = criterion(logits_v, labels)
            loss_c = criterion(logits_c, labels)
            loss_a = criterion(logits_a, labels)
            loss = loss_main + 0.3 * loss_v + 0.3 * loss_c + 0.3 * loss_a
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
            preds = torch.argmax(logits_main, dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)
            loop.set_postfix(loss=loss.item(), acc=train_correct/train_total)
        scheduler.step()
        model.eval()
        val_correct, val_total, val_loss = 0, 0, 0.0
        with torch.no_grad():
            for v, c, a, t, l in val_loader:
                v, c, a, t, l = v.to(DEVICE), c.to(DEVICE), a.to(DEVICE), t.to(DEVICE), l.to(DEVICE).long()
                outputs = model(v, c, a, t)
                v_loss = criterion(outputs, l)
                val_loss += v_loss.item()
                v_preds = torch.argmax(outputs, dim=1)
                val_correct += (v_preds == l).sum().item()
                val_total += l.size(0)
        epoch_val_acc = val_correct / val_total
        print(f"Summary: Train Loss: {train_loss/len(train_loader):.4f} | Val Loss: {val_loss/len(val_loader):.4f} | Val Acc: {epoch_val_acc:.4f}")
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), "best_gnn_model.pth")
            print(f"⭐ Model saved! Best Acc: {best_val_acc:.4f}")
if __name__ == "__main__":
    train_model()