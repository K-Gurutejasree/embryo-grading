import os
import zipfile
import argparse

import torch
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp

from dataset import EmbryoDataset, transform

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def extract_dataset(zip_path, extract_to):
    """Extract a Roboflow-style dataset zip (train/valid/test folders)."""
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print("✅ Dataset extracted!")
    print(os.listdir(extract_to))


def build_model():
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=3   # ← MULTI-CLASS
    ).to(DEVICE)
    return model


def multiclass_iou(pred, mask, num_classes=3):

    pred = torch.argmax(pred, dim=1)

    ious = []

    for cls in range(num_classes):

        pred_inds = pred == cls
        target_inds = mask == cls

        intersection = (pred_inds & target_inds).float().sum()
        union = (pred_inds | target_inds).float().sum()

        if union == 0:
            ious.append(torch.tensor(1.0))
        else:
            ious.append(intersection / union)

    return torch.mean(torch.stack(ious))


def train_epoch(model, loader, loss_fn, optimizer):

    model.train()
    total = 0

    for img, mask in loader:

        img, mask = img.to(DEVICE), mask.to(DEVICE)

        pred = model(img)
        loss = loss_fn(pred, mask)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total += loss.item()

    return total / len(loader)


def validate(model, loader, loss_fn):

    model.eval()
    total_loss = 0
    total_iou = 0

    with torch.no_grad():

        for img, mask in loader:

            img = img.to(DEVICE)
            mask = mask.to(DEVICE)

            pred = model(img)

            loss = loss_fn(pred, mask)

            total_loss += loss.item()
            total_iou += multiclass_iou(pred, mask).item()

    return total_loss / len(loader), total_iou / len(loader)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip_path", default=None,
                         help="Path to dataset zip (optional, skip if already extracted)")
    parser.add_argument("--data_root", default="data/dataset",
                         help="Root folder containing train/valid/test subfolders")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--start_epoch", type=int, default=8,
                         help="Matches original colab loop's starting epoch index")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out_path", default="models/last.pth",
                         help="Where to save the final-epoch weights")
    parser.add_argument("--best_path", default="models/best.pth",
                         help="Where to save the best-validation-IoU weights (like YOLO's best.pt)")
    args = parser.parse_args()

    print("Device:", DEVICE)

    if args.zip_path:
        extract_dataset(args.zip_path, args.data_root)

    train_ds = EmbryoDataset(os.path.join(args.data_root, "train"), transform)
    val_ds = EmbryoDataset(os.path.join(args.data_root, "valid"), transform)
    test_ds = EmbryoDataset(os.path.join(args.data_root, "test"), transform)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=4)

    model = build_model()
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    os.makedirs(os.path.dirname(args.best_path), exist_ok=True)

    best_iou = -1.0

    for epoch in range(args.start_epoch, args.epochs):

        tr_loss = train_epoch(model, train_loader, loss_fn, optimizer)
        vl_loss, vl_iou = validate(model, val_loader, loss_fn)

        print(f"\nEpoch {epoch + 1}")
        print("Train Loss:", tr_loss)
        print("Val Loss:", vl_loss)
        print("Segmentation Accuracy (IoU):", vl_iou)

        if vl_iou > best_iou:
            best_iou = vl_iou
            torch.save(model.state_dict(), args.best_path)
            print(f"⭐ New best IoU ({best_iou:.4f}) — saved to {args.best_path}")

    torch.save(model.state_dict(), args.out_path)
    print(f"✅ Final model saved to {args.out_path}")
    print(f"🏆 Best model saved to {args.best_path} (val IoU: {best_iou:.4f})")


if __name__ == "__main__":
    main()
