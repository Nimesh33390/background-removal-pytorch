# inference.py
# Script to use the trained model on a single image

import torch
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
import argparse
import config

def remove_background(model, image_path, device):
    model.eval()

    # Preprocessing transform (without augmentation)
    transform = A.Compose([
        A.Resize(config.IMG_HEIGHT, config.IMG_WIDTH),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        ToTensorV2(),
    ])

    original_image = Image.open(image_path).convert("RGB")
    image_np = np.array(original_image)
    
    augmented = transform(image=image_np)
    input_tensor = augmented['image'].unsqueeze(0).to(device)

    with torch.no_grad():
        output_mask = model(input_tensor)

    # Post-processing
    output_mask = torch.sigmoid(output_mask).squeeze().cpu().numpy()
    output_mask = (output_mask > 0.5).astype(np.uint8) * 255
    
    mask = Image.fromarray(output_mask, mode='L').resize(original_image.size, Image.NEAREST)
    
    # Apply mask
    rgba_image = original_image.convert("RGBA")
    rgba_image.putalpha(mask)

    return rgba_image

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Remove background from an image.")
    parser.add_argument("--image", type=str, required=True, help="Path to the input image.")
    parser.add_argument("--output", type=str, default="result.png", help="Path to save the output image.")
    args = parser.parse_args()

    # Load model
    model = smp.Unet(
        encoder_name=config.ENCODER,
        encoder_weights=None, # Not needed for inference
        in_channels=3,
        classes=1,
    ).to(config.DEVICE)
    model.load_state_dict(torch.load(config.MODEL_PATH))
    print("Model loaded successfully.")

    # Perform inference
    result_image = remove_background(model, args.image, config.DEVICE)
    result_image.save(args.output)
    print(f"✅ Background removed. Result saved to {args.output}")