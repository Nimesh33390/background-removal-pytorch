# train.py
# Updated training script for pre-defined dataset splits (DUTS)

import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import segmentation_models_pytorch as smp
import os

# Import from other files
import config
from dataset import BackgroundRemovalDataset, get_transforms

# ... (save_checkpoint, load_checkpoint, train_one_epoch, evaluate_model functions are the same) ...
def save_checkpoint(state, filename=config.CHECKPOINT_PATH):
    print("=> Saving checkpoint")
    torch.save(state, filename)

def load_checkpoint(checkpoint, model, optimizer, scheduler):
    print("=> Loading checkpoint")
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    return checkpoint['epoch']

def train_one_epoch(loader, model, optimizer, loss_fn, scaler, device):
    model.train()
    loop = tqdm(loader)
    running_loss = 0.0
    for data, targets in loop:
        data, targets = data.to(device), targets.to(device)
        with torch.cuda.amp.autocast():
            predictions = model(data)
            loss = loss_fn(predictions, targets)
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loop.set_postfix(loss=loss.item())
        running_loss += loss.item()
    return running_loss / len(loader)

def evaluate_model(loader, model, loss_fn, device):
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds = model(x)
            loss = loss_fn(preds, y)
            val_loss += loss.item()
    model.train()
    return val_loss / len(loader)

def main():
    print(f"🚀 Using device: {config.DEVICE}")
    writer = SummaryWriter(f"runs/duts_remover")

    # --- Data Loading using DUTS pre-defined splits ---
    train_transform, val_transform = get_transforms(config.IMG_WIDTH, config.IMG_HEIGHT)

    # ✨ NO MORE random_split ✨
    # Create the training dataset from the DUTS-TR folder
    train_ds = BackgroundRemovalDataset(
        image_dir=config.TRAIN_IMG_DIR,
        mask_dir=config.TRAIN_MASK_DIR,
        transform=train_transform
    )

    # Create the validation dataset from the DUTS-TE folder
    val_ds = BackgroundRemovalDataset(
        image_dir=config.VAL_IMG_DIR,
        mask_dir=config.VAL_MASK_DIR,
        transform=val_transform
    )

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    print(f"Training with {len(train_ds)} images.")
    print(f"Validating with {len(val_ds)} images.")

    print("🧠 Loading U-Net model...")
    model = smp.Unet(
        encoder_name=config.ENCODER, encoder_weights=config.ENCODER_WEIGHTS,
        in_channels=3, classes=1, activation='sigmoid'
    ).to(config.DEVICE)

    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.1, verbose=True)
    scaler = torch.cuda.amp.GradScaler()
    start_epoch = 0
    
    if os.path.exists(config.CHECKPOINT_PATH):
        last_epoch = load_checkpoint(torch.load(config.CHECKPOINT_PATH), model, optimizer, scheduler)
        start_epoch = last_epoch + 1

    print("🏋️ Starting training...")
    for epoch in range(start_epoch, config.NUM_EPOCHS):
        train_loss = train_one_epoch(train_loader, model, optimizer, loss_fn, scaler, config.DEVICE)
        val_loss = evaluate_model(val_loader, model, loss_fn, config.DEVICE)
        scheduler.step(val_loss)

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/validation", val_loss, epoch)
        writer.add_scalar("Learning Rate", optimizer.param_groups[0]['lr'], epoch)
        print(f"Epoch {epoch+1}/{config.NUM_EPOCHS}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        checkpoint = {'epoch': epoch, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict()}
        save_checkpoint(checkpoint)
    
    writer.close()
    torch.save(model.state_dict(), config.MODEL_PATH)
    print(f"✅ Final model saved to {config.MODEL_PATH}")

if __name__ == "__main__":
    main()
