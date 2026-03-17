import torch
import os
PROCESSED_DIR = r"F:\DeepLearn\Processed_Data\All_Samples"
TARGET_KEYWORDS = ["Normal", "BPFI", "BPFO", "Unbalance", "Misalign"]
NUM_CLASSES = len(TARGET_KEYWORDS)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
EPOCHS = 100
LR = 5e-4
WEIGHT_DECAY = 1e-2
LABEL_SMOOTHING = 0.1