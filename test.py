import glob
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader

from config import *
from dataset import FaultDiagnosisDataset
from model import NetworkFlowModel

# ==========================================
# 1. 鲁棒性评估逻辑 (新增详细报告返回)
# ==========================================
def evaluate_robustness(model, loader, mask_vib=False, mask_cur=False, mask_aud=False, mask_temp=False):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for vib, cur, audio, temp, labels in loader:
            vib, cur, audio, temp, labels = vib.to(DEVICE), cur.to(DEVICE), audio.to(DEVICE), temp.to(DEVICE), labels.to(DEVICE).long()
            
            if mask_vib: vib = torch.zeros_like(vib)
            if mask_cur: cur = torch.zeros_like(cur)
            if mask_aud: audio = torch.zeros_like(audio)
            if mask_temp: temp = torch.zeros_like(temp)
            
            outputs = model(vib, cur, audio, temp)
            preds = torch.argmax(outputs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    # 计算整体准确率
    acc = accuracy_score(all_labels, all_preds) * 100
    # 计算详细的分类报告（精确率、召回率、F1）
    report = classification_report(
        all_labels, all_preds, 
        target_names=TARGET_KEYWORDS, 
        zero_division=0, 
        digits=4
    )
    return acc, report

# ==========================================
# 2. 特征可视化逻辑 (混淆矩阵 + t-SNE) -> 保持不变
# ==========================================
def generate_pictures(model, loader):
    print("\n" + "="*55)
    print("🎨 Generating Confusion Matrix & t-SNE...")
    print("="*55)
    
    all_preds, all_labels, all_features = [], [], []

    with torch.no_grad():
        for vib, cur, audio, temp, labels in loader:
            vib, cur, audio, temp = vib.to(DEVICE), cur.to(DEVICE), audio.to(DEVICE), temp.to(DEVICE)
            
            # 手动执行前向传播以提取高维特征供 t-SNE 使用
            ev = model.vib_micro(model.vib_net(vib))
            ec = model.cur_micro(model.cur_net(cur))
            ea = model.aud_micro(model.aud_net(audio))
            
            # 同样应用幽灵特征击杀器以防万一
            if vib.abs().max() < 1e-6: ev = torch.zeros_like(ev)
            if cur.abs().max() < 1e-6: ec = torch.zeros_like(ec)
            if audio.abs().max() < 1e-6: ea = torch.zeros_like(ea)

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

    # 画图 1: 混淆矩阵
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

    # 画图 2: t-SNE
    print("⏳ Calculating t-SNE (This might take a minute)...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    tsne_results = tsne.fit_transform(all_features)
    
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(tsne_results[:, 0], tsne_results[:, 1], 
                          c=all_labels, cmap='Set1', alpha=0.7, s=15)
    handles, _ = scatter.legend_elements()
    plt.legend(handles, TARGET_KEYWORDS, title="Fault Classes")
    plt.title('t-SNE Visualization of Fused Features', fontsize=14)
    plt.tight_layout()
    plt.savefig('tsne_plot.png', dpi=300)
    plt.close()
    print("✅ Saved 'tsne_plot.png'")

# ==========================================
# 主流程控制 (优化了打印逻辑)
# ==========================================
def run_all_tests():
    print("Loading Test Set...")
    all_files = glob.glob(os.path.join(PROCESSED_DIR, "*.npz"))
    test_ds = FaultDiagnosisDataset(all_files, mode='test')
    loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    
    model = NetworkFlowModel(num_classes=NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load("best_gnn_model.pth", map_location=DEVICE, weights_only=True))
    model.eval()
    
    print("\n" + "="*65)
    print("🛡️ ADVANCED ROBUSTNESS TEST SUITE (With F1-Scores) 🛡️")
    print("="*65)
    
    results = {}
    
    # 定义测试场景字典，方便循环打印
    test_scenarios = [
        ('All Intact', '✅ [All Modalities Intact]', {}),
        ('No Vib', '⚠️ [Vibration Masked]', {'mask_vib': True}),
        ('No Cur', '⚠️ [Current Masked]', {'mask_cur': True}),
        ('No Aud', '⚠️ [Audio Masked]', {'mask_aud': True}),
        ('No Temp', '⚠️ [Temperature Masked]', {'mask_temp': True}),
        ('No Vib&Cur', '🚨 [Vib & Cur Masked]', {'mask_vib': True, 'mask_cur': True}),
        ('No Vib&Aud', '🚨 [Vib & Aud Masked]', {'mask_vib': True, 'mask_aud': True}),
    ]
    
    # 循环执行测试并打印详细报告
    for short_name, print_label, kwargs in test_scenarios:
        acc, report = evaluate_robustness(model, loader, **kwargs)
        results[short_name] = acc
        print(f"\n{print_label}   Overall Acc: {acc:.2f}%")
        print("-" * 65)
        print(report)
    
    print("="*65)
    print("📊 Generating Robustness Bar Chart...")
    
    # 生成鲁棒性图表
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))
    labels = list(results.keys())
    values = list(results.values())
    colors = ['#2ca02c'] + ['#ff7f0e'] * 4 + ['#d62728'] * 2
    bars = plt.bar(labels, values, color=colors, edgecolor='black', linewidth=1.2, alpha=0.85)
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + 1.5, f'{yval:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    plt.title('Model Robustness Under Modality Missing Scenarios', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
    plt.ylim(0, 110)
    plt.xticks(rotation=20, ha='right', fontsize=12)
    plt.tight_layout()
    plt.savefig('robustness_chart.png', dpi=300)
    plt.close()
    print("✅ Saved 'robustness_chart.png'")
    
    # 运行混淆矩阵和t-SNE可视化
    generate_pictures(model, loader)

if __name__ == "__main__":
    run_all_tests()