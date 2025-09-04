# evaluate.py
# Updated script to evaluate on the DUTS test set

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import jaccard_score, f1_score
import numpy as np
import segmentation_models_pytorch as smp
from tqdm import tqdm

import config
from dataset import BackgroundRemovalDataset, get_transforms

# ... (check_metrics function is the same) ...
def check_metrics(loader, model, device):
    model.eval()
    all_targets, all_preds = [], []
    with torch.no_grad():
        for x, y in tqdm(loader, desc="Evaluating"):
            x, y = x.to(device), y.to(device)
            preds = torch.sigmoid(model(x))
            preds = (preds > 0.5).float()
            all_preds.append(preds.view(-1).cpu().numpy())
            all_targets.append(y.view(-1).cpu().numpy())
    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    dice = f1_score(all_targets, all_preds, zero_division=0)
    iou = jaccard_score(all_targets, all_preds, zero_division=0)
    model.train()
    return dice, iou

def main():
    print(f"🚀 Using device: {config.DEVICE}")

    # --- Data Loading using DUTS test split ---
    _, val_transform = get_transforms(config.IMG_WIDTH, config.IMG_HEIGHT)

    # ✨ NO MORE random_split ✨
    # Create the test dataset from the DUTS-TE folder
    test_ds = BackgroundRemovalDataset(
        image_dir=config.VAL_IMG_DIR,
        mask_dir=config.VAL_MASK_DIR,
        transform=val_transform
    )
    test_loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE, shuffle=False)
    print(f"Evaluating on {len(test_ds)} test images.")

    # --- Load Model ---
    print("🧠 Loading trained model for evaluation...")
    model = smp.Unet(
        encoder_name=config.ENCODER, encoder_weights=None,
        in_channels=3, classes=1
    ).to(config.DEVICE)
    model.load_state_dict(torch.load(config.MODEL_PATH))

    # --- Calculate Metrics ---
    dice_score, iou_score = check_metrics(test_loader, model, config.DEVICE)
    
    print("\n--- DUTS Test Set Evaluation Results ---")
    print(f"Dice Score (F1): {dice_score:.4f}")
    print(f"IoU Score (Jaccard): {iou_score:.4f}")
    print("--------------------------------------")

if __name__ == "__main__":
    main()
