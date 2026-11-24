"""Inference module for running super-resolution on test images."""
import torch
import numpy as np


def run_inference(model: torch.nn.Module, image: np.ndarray,
                  device: str = None) -> np.ndarray:
    """Run inference on a single image.

    Args:
        model: Trained model
        image: Input image array (H, W, C) in [0, 1]
        device: Force device; default auto-selects CUDA if available

    Returns:
        Super-resolved image (H, W, C) in [0, 1]
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()

    # HWC -> CHW -> NCHW
    img = np.transpose(image, (2, 0, 1))
    img = torch.from_numpy(img.astype(np.float32)).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img)

    # NCHW -> HWC
    output = output.squeeze(0).cpu().numpy()
    output = np.transpose(output, (1, 2, 0))
    return np.clip(output, 0.0, 1.0)


def visualize_results(input_img: np.ndarray, enhanced_img: np.ndarray,
                      output_path: str):
    """Visualize input and enhanced images side-by-side.

    Args:
        input_img: Input image (H, W, C) in [0, 1]
        enhanced_img: Super-resolved image (H, W, C) in [0, 1]
        output_path: Path to save the visualization
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(input_img)
    axes[0].set_title("Original Thermal Image")
    axes[0].axis("off")

    axes[1].imshow(enhanced_img)
    axes[1].set_title("Super-Resolved Thermal Image")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close()
