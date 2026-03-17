import torch
import glob
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
from config import *
from dataset import FaultDiagnosisDataset
from model import NetworkFlowModel
def generate_pictures():
    print("Loading Model and Test Data for Visualization...")
    all_files = glob.glob(os.path.join(PROCESSED_DIR, "*.npz"))
    test_ds = FaultDiagnosisDataset(all_files, mode='test')
    loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    model = NetworkFlowModel(num_classes=NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load("best_gnn_model.pth", map_location=DEVICE, weights_only=True))
    model.eval()
    all_preds = []
    all_labels = []
    all_features = []
    print("Extracting features and predictions...")
    with torch.no_grad():
        for vib, cur, audio, temp, labels in loader:
            vib, cur, audio, temp = vib.to(DEVICE), cur.to(DEVICE), audio.to(DEVICE), temp.to(DEVICE)
            ev = model.vib_micro(model.vib_net(vib))
            ec = model.cur_micro(model.cur_net(cur))
            ea = model.aud_micro(model.aud_net(audio))
            fv, fc, fa = model.gnn_fusion(ev, ec, ea)
            v_rms = torch.sqrt(torch.mean(vib**2, dim=2) + 1e-8)
            c_rms = torch.sqrt(torch.mean(cur**2, dim=2) + 1e-8)
            a_rms = torch.sqrt(torch.mean(audio**2, dim=2) + 1e-8)
            v_max = torch.max(torch.abs(vib), dim=2)[0]
            ref_info = torch.cat([v_rms, v_max, c_rms, a_rms, temp], dim=1)
            feat = torch.cat([fv, fc, fa, ref_info], dim=1)
            logits = model.classifier(feat)
            preds = logits.argmax(dim=1)
            all_features.append(feat.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    all_features = np.concatenate(all_features, axis=0)
    print("Drawing Confusion Matrix...")
    cm = confusion_matrix(all_labels, all_preds)
    cm_perc = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_perc, annot=True, fmt='.2f', cmap='Blues', 
                xticklabels=TARGET_KEYWORDS, yticklabels=TARGET_KEYWORDS)
    plt.title('Normalized Confusion Matrix', fontsize=14)
    plt.ylabel('True Fault Type', fontsize=12)
    plt.xlabel('Predicted Fault Type', fontsize=12)
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300)
    plt.close()
    print("✅ Saved 'confusion_matrix.png'")
    print("Calculating t-SNE (This might take a minute)...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    tsne_results = tsne.fit_transform(all_features)
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(tsne_results[:, 0], tsne_results[:, 1], 
                          c=all_labels, cmap='Set1', alpha=0.7, s=15)
    handles, _ = scatter.legend_elements()
    plt.legend(handles, TARGET_KEYWORDS, title="Fault Classes")
    plt.title('t-SNE Visualization of GNN Fused Features', fontsize=14)
    plt.xlabel('t-SNE Dimension 1')
    plt.ylabel('t-SNE Dimension 2')
    plt.tight_layout()
    plt.savefig('tsne_plot.png', dpi=300)
    plt.close()
    print("✅ Saved 'tsne_plot.png'")
if __name__ == "__main__":
    generate_pictures()