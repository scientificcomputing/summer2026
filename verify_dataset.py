import numpy as np
import matplotlib.pyplot as plt

def verify_saved_dataset(filename="digicells_fno_dataset.npz"):
    # 1. Load the dataset
    print(f"Loading {filename}...")
    data = np.load(filename)
    
    inputs = data["inputs"]    # Shape: (N, H, W)
    targets = data["targets"]  # Shape: (N, H, W)
    
    print(f"Dataset shapes:")
    print(f"  Inputs (Geometry Mask φ): {inputs.shape}")
    print(f"  Targets (Voltage u):     {targets.shape}")
    
    if inputs.shape[0] == 0:
        print("Error: The dataset is empty!")
        return

    # 2. Pick a sample. Index can be chosen manually
    sample_idx = 0

    # Check if the array is 3D or 4D and slice accordingly
    if inputs.ndim == 4:
        phi_sample = inputs[sample_idx, 0, :, :]
        u_sample = targets[sample_idx, 0, :, :]
    else:
        phi_sample = inputs[sample_idx, :, :]
        u_sample = targets[sample_idx, :, :]

    print(f"\nInspecting sample {sample_idx}:")
    print(f"  Geometry φ min/max: {phi_sample.min():.2f} / {phi_sample.max():.2f} (Should be 0.0 and 1.0)")
    print(f"  Voltage u min/max:    {u_sample.min():.4f} / {u_sample.max():.4f}")

    # 3. Plot them side-by-side to visually check if they make sense
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    
    im0 = axes[0].imshow(phi_sample.T, origin='lower', extent=[0, 1, 0, 1], cmap='gray')
    axes[0].set_title(r"Input: Cell Geometry ($\phi$ a.k.a mask)")
    fig.colorbar(im0, ax=axes[0])
    
    im1 = axes[1].imshow(u_sample.T, origin='lower', extent=[0, 1, 0, 1], cmap='viridis')
    axes[1].set_title(r"Target: Voltage Solution ($u$)")
    fig.colorbar(im1, ax=axes[1])
    
    plt.tight_layout()
    output_plot = "sample_verification.png"
    plt.savefig(output_plot, dpi=300)
    print(f"\n[Success] Verification plots saved to '{output_plot}'. Open it to visually inspect your data!")

if __name__ == "__main__":
    verify_saved_dataset()