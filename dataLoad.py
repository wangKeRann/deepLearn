import numpy as np
import scipy.io as sio
from nptdms import TdmsFile
import os
import glob
class MultiSourceProcessor:
    def __init__(self, win_len=1024, base_stride=512):
        self.win_len = win_len
        self.base_stride = base_stride
    def load_vib(self, path):
        try:
            mat = sio.loadmat(path)
            if 'Signal' not in mat: return None
            signal_struct = mat['Signal']
            y_values = signal_struct[0, 0]['y_values']
            values = y_values[0, 0]['values']
            data = values if values.shape[0] != 4 else values.T
            return data
        except Exception as e:
            print(f"   ❌ 振动读取失败: {e}")
            return None
    def load_tdms(self, path):
        if not os.path.exists(path): return None, None
        try:
            tdms = TdmsFile.read(path)
            group = tdms['Log']
            try:
                t_a = group['cDAQ9185-1F486B5Mod1/ai0'].data
                t_b = group['cDAQ9185-1F486B5Mod1/ai1'].data
                len_temp = max(len(t_a), len(t_b))
                if len(t_a)==0: t_a=np.zeros(len_temp)
                if len(t_b)==0: t_b=np.zeros(len_temp)
                temp = np.stack([t_a, t_b], axis=1)
            except: temp = None
            try: raw_u = group['cDAQ9185-1F486B5Mod2/ai0'].data
            except: raw_u = np.array([])
            try: raw_v = group['cDAQ9185-1F486B5Mod2/ai2'].data
            except: raw_v = np.array([])
            try: raw_w = group['cDAQ9185-1F486B5Mod2/ai3'].data
            except: raw_w = np.array([])
            max_len = max(len(raw_u), len(raw_v), len(raw_w))
            if max_len == 0: return None, temp
            def pad_signal(sig, target_len):
                if len(sig) == 0: return np.zeros(target_len)
                elif len(sig) < target_len: return np.pad(sig, (0, target_len - len(sig)), 'constant')
                else: return sig[:target_len]
            cur = np.stack([pad_signal(raw_u, max_len), pad_signal(raw_v, max_len), pad_signal(raw_w, max_len)], axis=1)
            if temp is None: temp = np.zeros((max_len, 2))
            final_len = min(len(cur), len(temp))
            return cur[:final_len], temp[:final_len]
        except:
            return None, None
    def load_audio(self, path):
        if not os.path.exists(path): return None
        try:
            mat = sio.loadmat(path)
            values = mat['Signal'][0, 0]['y_values'][0, 0]['values']
            if values.shape[0] == 1: values = values.T
            return values[::2]
        except: return None
    def process_one_case(self, vib_path, tdms_path, audio_path, save_dir):
        base_name = os.path.splitext(os.path.basename(vib_path))[0]
        save_name = os.path.join(save_dir, base_name)
        is_target = False
        target_keywords = ["Normal", "BPFI", "BPFO", "Unbalance", "Misalign"]
        for kw in target_keywords:
            if kw in base_name:
                is_target = True
                break
        if not is_target: return
        vib = self.load_vib(vib_path)
        if vib is None: return
        cur, temp = self.load_tdms(tdms_path)
        audio = self.load_audio(audio_path)
        valid_lens = [len(vib)]
        if cur is not None: valid_lens.append(len(cur))
        if temp is not None: valid_lens.append(len(temp))
        if audio is not None: valid_lens.append(len(audio))
        final_len = min(valid_lens)
        vib = vib[:final_len]
        cur = cur[:final_len] if cur is not None else np.zeros((final_len, 3))
        temp = temp[:final_len] if temp is not None else np.zeros((final_len, 2))
        audio = audio[:final_len] if audio is not None else np.zeros((final_len, 1))
        current_stride = 128 if "Normal" in base_name else 512
        num_samples = (final_len - self.win_len) // current_stride + 1
        if num_samples <= 0: return
        samples_vib, samples_audio, samples_cur, samples_temp = [], [], [], []
        for i in range(num_samples):
            start = i * current_stride
            end = start + self.win_len
            samples_vib.append(vib[start:end])
            samples_audio.append(audio[start:end])
            samples_cur.append(cur[start:end])
            samples_temp.append(np.mean(temp[start:end], axis=0))
        np.savez(f"{save_name}.npz", vib=np.array(samples_vib), audio=np.array(samples_audio),
                 cur=np.array(samples_cur), temp=np.array(samples_temp))
if __name__ == "__main__":
    root_dir = r"F:\DeepLearn"
    out_dir = os.path.join(root_dir, "Processed_Data", "All_Samples")
    os.makedirs(out_dir, exist_ok=True)
    processor = MultiSourceProcessor()
    vib_dir = os.path.join(root_dir, "vibration")
    print(f"📂 正在扫描目录: {vib_dir}")
    vib_files = glob.glob(os.path.join(vib_dir, "*.mat"))
    print(f"🔎 发现 {len(vib_files)} 个 .mat 文件")
    if len(vib_files) == 0:
        print("❌ 错误：没找到任何 .mat 文件，请检查路径是否正确！")
    for vp in vib_files:
        bn = os.path.splitext(os.path.basename(vp))[0]
        target_keywords = ["Normal", "BPFI", "BPFO", "Unbalance", "Misalign"]
        if not any(kw in bn for kw in target_keywords):
            print(f"⏭️ 跳过不匹配的文件: {bn}")
            continue
        processor.process_one_case(vp, 
                                   os.path.join(root_dir, "current,temp", bn+".tdms"), 
                                   os.path.join(root_dir, "acoustic", bn+".mat"), 
                                   out_dir)