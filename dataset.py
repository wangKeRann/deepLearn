import os
import torch
import numpy as np
from torch.utils.data import Dataset
from config import TARGET_KEYWORDS

class FaultDiagnosisDataset(Dataset):
    def __init__(self, file_paths, mode='train'):
        self.samples = []
        self.labels = []
        self.mode = mode
        for fp in file_paths:
            if not os.path.exists(fp): continue
            try:
                data = np.load(fp)
                v, c, a, t = data['vib'], data['cur'], data['audio'], data['temp']
                fname = os.path.basename(fp)
                label = -1
                for idx, kw in enumerate(TARGET_KEYWORDS):
                    if kw in fname:
                        label = idx
                        break
                
                if label == -1: continue
                total_samples = len(v)
                train_end = int(total_samples * 0.70)
                val_end = int(total_samples * 0.85)
                if mode == 'train':
                    start_idx, end_idx = 0, train_end - 5 
                elif mode == 'val':
                    start_idx, end_idx = train_end + 5, val_end - 5
                else: 
                    start_idx, end_idx = val_end + 5, total_samples
                if start_idx < end_idx:
                    for i in range(start_idx, end_idx):
                        self.samples.append({
                            'vib': v[i], 'cur': c[i], 'audio': a[i], 'temp': t[i]
                        })
                        self.labels.append(label)
            except Exception as e:
                print(f"Error loading {fp}: {e}")
                continue
    def __len__(self): 
        return len(self.samples)
    def __getitem__(self, idx):
        s = self.samples[idx]
        def z_score(x): 
            return (x - np.mean(x)) / (np.std(x) + 1e-6)
        vib = torch.FloatTensor(z_score(s['vib']).T)
        cur = torch.FloatTensor(z_score(s['cur']).T)
        audio = torch.FloatTensor(z_score(s['audio']).T)
        temp = torch.FloatTensor((s['temp'] - 40.0) / 20.0)
        return vib, cur, audio, temp, self.labels[idx]