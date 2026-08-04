import torch
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import matplotlib.pyplot as plt

class DigiCellsDataset(Dataset):
    def __init__(self, npz_file_path="digicells_fno_dataset.npz"):
        """
        Loads the DigiCells data from a .npz file and prepares it for PyTorch.
        """
        print(f"Loading dataset from {npz_file_path}...")
        
        # 1. Load the data using NumPy[cite: 2, 3]
        data = np.load(npz_file_path)
        inputs_np = data["inputs"]    # The geometry masks (phi)[cite: 2, 3]
        targets_np = data["targets"]  # The voltage solutions (u)[cite: 2, 3]
        
        # 2. Convert NumPy arrays to PyTorch Tensors
        self.inputs = torch.tensor(inputs_np, dtype=torch.float32)
        self.targets = torch.tensor(targets_np, dtype=torch.float32)
        
        print(f"Dataset loaded successfully! Tensor shape: {self.inputs.shape}")

    def __len__(self):
        """Tells PyTorch the total number of samples."""
        return len(self.inputs)

    def __getitem__(self, idx):
        """Fetches a single sample from the dataset."""
        return self.inputs[idx], self.targets[idx]

def get_dataloaders(file_path="digicells_fno_dataset.npz", batch_size=32, train_split=0.8):
    """
    Helper function to split the data into training and testing sets, 
    and wrap them in DataLoaders.
    """
    # Create the full dataset
    full_dataset = DigiCellsDataset(file_path)
    
    # Calculate how many samples go to training vs validation
    total_samples = len(full_dataset)
    train_size = int(train_split * total_samples)
    val_size = total_samples - train_size
    
    # Randomly split the dataset
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    # Wrap them in DataLoaders (this handles batching and shuffling automatically)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader

if __name__ == "__main__":
    # --- TOGGLE VISUAL CHECK ---
    # Set to True to generate the plot, False to just test loading
    VISUALIZE_CHECK = True 
    
    # 1. Test the DataLoader
    train_loader, val_loader = get_dataloaders()
    
    # Grab one batch of data
    inputs_batch, targets_batch = next(iter(train_loader))
    print(f"\nBatch Inputs shape: {inputs_batch.shape}")
    print(f"Batch Targets shape: {targets_batch.shape}")

    # 2. Visually inspect the data if VISUALIZE_CHECK is set to true
    if VISUALIZE_CHECK:
        import matplotlib.pyplot as plt

        # Extract the very first sample from the batch
        # .squeeze() removes the channel dimension (1) so matplotlib can plot it
        sample_input = inputs_batch[0].squeeze().numpy()
        sample_target = targets_batch[0].squeeze().numpy()

        # Plot the PyTorch tensors side-by-side
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        
        im0 = axes[0].imshow(sample_input.T, origin='lower', extent=[0, 1, 0, 1], cmap='gray')
        axes[0].set_title("PyTorch Tensor: Input Mask")
        fig.colorbar(im0, ax=axes[0])
        
        im1 = axes[1].imshow(sample_target.T, origin='lower', extent=[0, 1, 0, 1], cmap='viridis')
        axes[1].set_title("PyTorch Tensor: Target Voltage")
        fig.colorbar(im1, ax=axes[1])
        
        plt.tight_layout()
        output_filename = "dataloader_check.png"
        plt.savefig(output_filename, dpi=300)
        print(f"\nSaved visual check to '{output_filename}'")