import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from model import AttentionUNet
from loss import DiceBCELoss
from dataset import WireDataset

# Hyperparameters
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LEARNING_RATE = 1e-4
BATCH_SIZE = 4
NUM_EPOCHS = 50
IMAGE_HEIGHT = 512
IMAGE_WIDTH = 512
NUM_WORKERS = 2
PIN_MEMORY = True
LOAD_MODEL = False
IMG_DIR = "dataset/images"
MASK_DIR = "dataset/masks"

def train_fn(loader, model, optimizer, loss_fn, scaler):
    loop = tqdm(loader)

    for batch_idx, (data, targets) in enumerate(loop):
        data = data.to(device=DEVICE)
        targets = targets.float().to(device=DEVICE)

        # Forward
        with torch.cuda.amp.autocast():
            predictions = model(data)
            loss = loss_fn(predictions, targets)

        # Backward
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # Update tqdm loop
        loop.set_postfix(loss=loss.item())

def main():
    model = AttentionUNet(n_channels=3, n_classes=1).to(DEVICE)
    loss_fn = DiceBCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    train_transform = get_train_transform(IMAGE_HEIGHT)
    val_transform = get_val_transform(IMAGE_HEIGHT)

    # Note: Ensure dataset folders exist and contain images/masks
    try:
        train_ds = WireDataset(
            images_dir=IMG_DIR + "/train",
            masks_dir=MASK_DIR + "/train",
            img_size=IMAGE_HEIGHT,
            is_train=True
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            pin_memory=PIN_MEMORY,
            shuffle=True,
        )
    except FileNotFoundError:
        print("Dataset not found. Please create 'dataset/images/train' and 'dataset/masks/train' folders.")
        return

    scaler = torch.cuda.amp.GradScaler()

    for epoch in range(NUM_EPOCHS):
        print(f"--- Epoch {epoch+1} ---")
        train_fn(train_loader, model, optimizer, loss_fn, scaler)

        # Save model
        checkpoint = {
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        torch.save(checkpoint, "wire_unet_checkpoint.pth")

if __name__ == "__main__":
    main()
