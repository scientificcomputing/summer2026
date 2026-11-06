import torch
import numpy as np
import matplotlib.pyplot as plt
import os

# Import your custom modules
from dataset import get_dataloaders
from fno_model import EMI_FNO

def evaluate_model():
    # --- 1. Configuration ---
    MODEL_PATH = "best_emi_fno_model.pth"
    DATA_PATH = "digicells_fno_dataset.npz"
    BATCH_SIZE = 8
    
    # We know we are running on CPU, so we explicitly set it
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running evaluation on: {device}")

    # --- 2. Load the Data and Normalizers ---
    print("Loading validation data...")
    # We only need the validation loader and the output normalizer
    _, val_loader, _, out_norm = get_dataloaders(
        file_path=DATA_PATH, 
        batch_size=BATCH_SIZE, 
        train_split=0.8
    )
    
    # Ensure normalizer is on the correct device
    out_norm = out_norm.to(device)

    # --- 3. Load the Trained Model ---
    print("Loading trained model weights...")
    model = EMI_FNO(modes1=16, modes2=16, width=20, padding=8).to(device)
    
    if not os.path.exists(MODEL_PATH):
        print(f"Error: {MODEL_PATH} not found. Please wait for training to finish!")
        return

    # map_location=device ensures it loads safely even if trained on a different hardware setup
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval() # Set model to evaluation mode

    # --- 4. Run Inference on a Single Batch ---
    print("Running inference on a validation batch...")
    inputs, targets_normalized = next(iter(val_loader))
    inputs = inputs.to(device)
    targets_normalized = targets_normalized.to(device)

    with torch.no_grad():
        preds_normalized = model(inputs)

    # --- 5. Decode to Physical Units ---
    preds_phys = out_norm.decode(preds_normalized)
    targets_phys = out_norm.decode(targets_normalized)
    
    # Calculate Absolute Error
    abs_error = torch.abs(preds_phys - targets_phys)
    
    # Calculate overall validation MSE for this batch
    batch_mse = torch.mean(abs_error ** 2).item()
    print(f"Batch Physical MSE: {batch_mse:.6e}")

    # --- 6. Visualization ---
    print("Generating comparison plot...")
    # Pick the first sample in the batch to visualize
    sample_idx = 0
    
    # Extract channel 0 (the geometry mask) from the input
    mask = inputs[sample_idx, 0, :, :].cpu().numpy()
    
    # Extract the physical target, prediction, and error
    target_img = targets_phys[sample_idx, 0, :, :].cpu().numpy()
    pred_img = preds_phys[sample_idx, 0, :, :].cpu().numpy()
    error_img = abs_error[sample_idx, 0, :, :].cpu().numpy()

    # Set up a 1x4 plot
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    
    # Plot 1: Geometry Mask
    im0 = axes[0].imshow(mask.T, origin='lower', extent=[0, 1, 0, 1], cmap='gray')
    axes[0].set_title(r"Input Geometry ($\phi$)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    # Plot 2: Ground Truth (FEniCSx)
    # We share the color scale (vmin, vmax) between Ground Truth and Prediction for fair comparison
    vmin = min(target_img.min(), pred_img.min())
    vmax = max(target_img.max(), pred_img.max())
    
    im1 = axes[1].imshow(target_img.T, origin='lower', extent=[0, 1, 0, 1], cmap='viridis', vmin=vmin, vmax=vmax)
    axes[1].set_title(r"Ground Truth Voltage ($u$)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    # Plot 3: FNO Prediction
    im2 = axes[2].imshow(pred_img.T, origin='lower', extent=[0, 1, 0, 1], cmap='viridis', vmin=vmin, vmax=vmax)
    axes[2].set_title(r"FNO Predicted Voltage ($u_\theta$)")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    # Plot 4: Absolute Error
    im3 = axes[3].imshow(error_img.T, origin='lower', extent=[0, 1, 0, 1], cmap='magma')
    axes[3].set_title("Absolute Error")
    fig.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plot_filename = "fno_evaluation_results.png"
    plt.savefig(plot_filename, dpi=300)
    print(f"\n[Success] Evaluation complete! Results saved to '{plot_filename}'")

if __name__ == "__main__":
    evaluate_model()