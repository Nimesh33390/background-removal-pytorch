# config.py
# Centralized configuration, updated for the DUTS dataset

import torch

# --- Project Paths ---
# Main DUTS dataset directory
DUTS_DATA_DIR = "data/DUTS/"

# Paths for the pre-defined Training Set
TRAIN_IMG_DIR = f"{DUTS_DATA_DIR}DUTS-TR/DUTS-TR-Image/"
TRAIN_MASK_DIR = f"{DUTS_DATA_DIR}DUTS-TR/DUTS-TR-Mask/"

# Paths for the pre-defined Testing/Validation Set
VAL_IMG_DIR = f"{DUTS_DATA_DIR}DUTS-TE/DUTS-TE-Image/"
VAL_MASK_DIR = f"{DUTS_DATA_DIR}DUTS-TE/DUTS-TE-Mask/"

# Path to save the final, fully trained model
MODEL_PATH = "unet_duts_scratch.pth"

# Path to save the training checkpoint for resuming
CHECKPOINT_PATH = "checkpoint_duts.pth"

# --- Device Configuration ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Model Hyperparameters ---
LEARNING_RATE = 1e-4
BATCH_SIZE = 8 # You might need to decrease this if you run out of GPU memory
NUM_EPOCHS = 50
IMG_HEIGHT = 256
IMG_WIDTH = 256

# --- U-Net Configuration ---
ENCODER = 'resnet34'
# Set to None to train from scratch, 'imagenet' to use pre-trained weights
ENCODER_WEIGHTS = None

