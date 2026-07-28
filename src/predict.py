import argparse

import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model():
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=3   # multiclass
    ).to(DEVICE)
    return model


def load_model(weights_path):
    model = build_model()
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    model.eval()
    print("✅ Model loaded!")
    return model


def fragmentation_percent(pred_mask):

    embryo_pixels = np.sum(pred_mask == 1)
    fragment_pixels = np.sum(pred_mask == 2)

    total_embryo = embryo_pixels + fragment_pixels

    fragmentation = (fragment_pixels / (total_embryo + 1e-6)) * 100

    return fragmentation


def grade_embryo(percent):

    if percent < 10:
        return "GOOD"
    elif percent < 25:
        return "MODERATE"
    else:
        return "POOR"


def segment_image(model, image_path):
    """Runs the model on one image and returns (img_rgb, pred_mask).
    Shared by the CLI (predict_fragmentation) and the Streamlit app."""

    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (256, 256))

    tensor = torch.tensor(img_resized / 255.0)\
        .permute(2, 0, 1).unsqueeze(0)\
        .float().to(DEVICE)

    with torch.no_grad():
        pred = model(tensor)

    pred_mask = torch.argmax(pred, dim=1)\
        .squeeze().cpu().numpy()

    return img_rgb, pred_mask


def predict_fragmentation(model, image_path, show=True):

    img_rgb, pred_mask = segment_image(model, image_path)

    percent = fragmentation_percent(pred_mask)
    grade = grade_embryo(percent)

    print("Fragmentation %:", percent)
    print("Grade:", grade)

    if show:
        plt.figure(figsize=(12, 4))

        plt.subplot(1, 3, 1)
        plt.imshow(img_rgb)
        plt.title("Original")

        plt.subplot(1, 3, 2)
        plt.imshow(pred_mask)
        plt.title("Segmentation")

        plt.subplot(1, 3, 3)
        plt.imshow(pred_mask == 2)
        plt.title("Fragments")

        plt.show()

    return percent, grade


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="models/unet_multiclass.pth")
    parser.add_argument("--image", required=True, help="Path to the embryo image to grade")
    parser.add_argument("--no_show", action="store_true", help="Skip plt.show() (e.g. headless run)")
    args = parser.parse_args()

    model = load_model(args.weights)
    predict_fragmentation(model, args.image, show=not args.no_show)


if __name__ == "__main__":
    main()
