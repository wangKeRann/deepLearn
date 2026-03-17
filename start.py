import os
import glob
from sklearn.model_selection import train_test_split

class DataManager:
    def __init__(self, root_dir):
        self.root_dir = root_dir
    def get_file_lists(self):
        data_dir = os.path.join(self.root_dir, "All_Samples")
        all_files = glob.glob(os.path.join(data_dir, "*.npz"))
        clean_files, clean_labels = [], []
        print(f"📂 正在扫描目录: {data_dir}")
        for f in all_files:
            fname = os.path.basename(f)
            label = -1
            if "Normal" in fname: label = 0
            elif "BPFI" in fname: label = 1
            elif "BPFO" in fname: label = 2
            elif "Unbalance" in fname: label = 3
            elif "Misalign" in fname: label = 4
            elif "Ball" in fname: label = 5
            if label != -1:
                clean_files.append(f)
                clean_labels.append(label)
        if len(clean_files) == 0:
            raise RuntimeError(f"❌ 在 {data_dir} 下没找到任何处理好的 .npz 文件，请先运行 processor.py")
        try:
            train_set, temp_set, _, temp_labels = train_test_split(
                clean_files, clean_labels, test_size=0.3, random_state=42, stratify=clean_labels
            )
        except ValueError:
            print("⚠️ 警告：某些类别样本太少，无法分层切分，已降级为普通随机切分")
            train_set, temp_set, _, temp_labels = train_test_split(
                clean_files, clean_labels, test_size=0.3, random_state=42
            )
        try:
            val_set, test_std_set = train_test_split(
                temp_set, test_size=0.66, random_state=42, stratify=temp_labels
            )
        except:
            val_set, test_std_set = train_test_split(
                temp_set, test_size=0.66, random_state=42
            )
        print(f"✅ 数据划分完成: Train={len(train_set)}, Val={len(val_set)}, Test={len(test_std_set)}")
        return {"train": train_set, "val": val_set, "test_std": test_std_set}