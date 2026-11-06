import torch
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import matplotlib.pyplot as plt

class UnitGaussianNormalizer:
    """
    Calculates the mean and standard deviation of a tensor and uses it to 
    standardize data to have zero mean and unit variance.
    """
    def __init__(self, tensor):
        # Calculate mean and std across the batch, height, and width, but keep channels separate
        self.mean = torch.mean(tensor, dim=[0, 2, 3], keepdim=True)
        self.std = torch.std(tensor, dim=[0, 2, 3], keepdim=True)
        self.eps = 1e-5 # Small constant to prevent division by zero

    def encode(self, tensor):
        """Standardizes the tensor."""
        return (tensor - self.mean) / (self.std + self.eps)

    def decode(self, tensor):
        """Un-standardizes the tensor back to its original scale."""
        return (tensor * (self.std + self.eps)) + self.mean

    def to(self, device):
        """Moves the mean and std tensors to the specified device."""
        self.mean = self.mean.to(device)
        self.std = self.std.to(device)
        return self

class DigiCellsDataset(Dataset):
    def __init__(self, npz_file_path="digicells_fno_dataset.npz"):
        """
        Loads the DigiCells data from a .npz file and prepares it for PyTorch.
        Appends spatial coordinate grids to the inputs.
        """
        print(f"Loading dataset from {npz_file_path}...")
        
        # 1. Load the data using NumPy
        data = np.load(npz_file_path)
        inputs_np = data["inputs"]    # Shape expected: (N, 1, 128, 128)
        targets_np = data["targets"]  # Shape expected: (N, 1, 128, 128)
        
        # 2. Convert NumPy arrays to PyTorch Tensors
        self.inputs = torch.tensor(inputs_np, dtype=torch.float32)
        self.targets = torch.tensor(targets_np, dtype=torch.float32)
        
        # 3. Generate Spatial Coordinate Grids (x and y)
        N_samples, channels, H, W = self.inputs.shape
        x_lin = torch.linspace(0, 1, W)
        y_lin = torch.linspace(0, 1, H)
        grid_y, grid_x = torch.meshgrid(y_lin, x_lin, indexing='ij')
        
        # Reshape grids to match the batch dimensions: (N, 1, H, W)
        grid_x = grid_x.unsqueeze(0).unsqueeze(0).repeat(N_samples, 1, 1, 1)
        grid_y = grid_y.unsqueeze(0).unsqueeze(0).repeat(N_samples, 1, 1, 1)
        
        # 4. Concatenate the geometry mask with the coordinate grids
        # The new shape will be (N, 3, 128, 128)
        self.inputs = torch.cat([self.inputs, grid_x, grid_y], dim=1)
        
        print(f"Dataset loaded successfully! Input tensor shape: {self.inputs.shape}")

    def __len__(self):
        """Tells PyTorch the total number of samples."""
        return len(self.inputs)

    def __getitem__(self, idx):
        """Fetches a single sample from the dataset."""
        return self.inputs[idx], self.targets[idx]

def get_dataloaders(file_path="digicells_fno_dataset.npz", batch_size=32, train_split=0.8):
    """
    Helper function to split the data, compute normalization statistics strictly 
    from the training set, apply normalization, and wrap in DataLoaders.
    """
    # Create the full dataset
    full_dataset = DigiCellsDataset(file_path)
    
    # Calculate how many samples go to training vs validation
    total_samples = len(full_dataset)
    train_size = int(train_split * total_samples)
    val_size = total_samples - train_size
    
    # Randomly split the dataset
    train_dataset, val_dataset = random_split(
    full_dataset, [train_size, val_size],
    generator=torch.Generator().manual_seed(2026)
)
    print("Computing normalization statistics from a subset of the training split...")
    # Extract up to 500 random training samples to calculate statistics safely
    train_indices = train_dataset.indices
    subset_size = min(500, len(train_indices))
    subset_indices = train_indices[:subset_size]
    
    train_inputs_subset = full_dataset.inputs[subset_indices]
    train_targets_subset = full_dataset.targets[subset_indices]
    
    # Initialize normalizers using the subset
    input_normalizer = UnitGaussianNormalizer(train_inputs_subset)
    target_normalizer = UnitGaussianNormalizer(train_targets_subset)
    
    # Free up the subset memory explicitly
    del train_inputs_subset
    del train_targets_subset

    print("Normalizing the dataset...")
    # Apply normalization to the entire dataset in memory
    full_dataset.inputs = input_normalizer.encode(full_dataset.inputs)
    full_dataset.targets = target_normalizer.encode(full_dataset.targets)
    
    # Wrap them in DataLoaders (this handles batching and shuffling automatically)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Return the normalizers too so we can un-standardize predictions later
    return train_loader, val_loader, input_normalizer, target_normalizer

if __name__ == "__main__":
    # --- TOGGLE VISUAL CHECK ---
    # Set to True to generate the plot, False to just test loading
    VISUALIZE_CHECK = True 
    
    # 1. Test the DataLoader and Normalizer
    train_loader, val_loader, in_norm, out_norm = get_dataloaders()
    
    # Grab one batch of data
    inputs_batch, targets_batch = next(iter(train_loader))
    print(f"\nBatch Inputs shape: {inputs_batch.shape}")
    print(f"Batch Targets shape: {targets_batch.shape}")

    # 2. Visually inspect the data if VISUALIZE_CHECK is set to true
    if VISUALIZE_CHECK:
        import matplotlib.pyplot as plt

        # Extract the very first sample from the batch
        # We un-normalize it just for visualizing what the network actually targets
        sample_input = inputs_batch[0]
        sample_target_unnormalized = out_norm.decode(targets_batch[0].unsqueeze(0)).squeeze().numpy()
        
        # We specifically plot channel 0 (the geometry mask) of the input
        mask_to_plot = sample_input[0].numpy()

        # Plot the PyTorch tensors side-by-side
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        
        im0 = axes[0].imshow(mask_to_plot.T, origin='lower', extent=[0, 1, 0, 1], cmap='gray')
        axes[0].set_title("Normalized Input: Channel 0 (Mask)")
        fig.colorbar(im0, ax=axes[0])
        
        im1 = axes[1].imshow(sample_target_unnormalized.T, origin='lower', extent=[0, 1, 0, 1], cmap='viridis')
        axes[1].set_title("Un-Normalized Target Voltage")
        fig.colorbar(im1, ax=axes[1])
        
        plt.tight_layout()
        output_filename = "dataloader_check.png"
        plt.savefig(output_filename, dpi=300)
        print(f"\nSaved visual check to '{output_filename}'")