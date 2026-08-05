import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import time
import os

# Import custom modules
from dataset import get_dataloaders
from fno_model import EMI_FNO
from loss import H1Loss

def train_model():
    # --- 1. Configuration & Hyperparameters ---
    EPOCHS = 200
    BATCH_SIZE = 8
    LEARNING_RATE = 0.0005
    DATA_PATH = "digicells_fno_dataset.npz"
    MODEL_SAVE_PATH = "best_emi_fno_model.pth"

    # Set device (CUDA if available, otherwise CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Starting training on device: {device}")

    # --- 2. Load Data ---
    print("Initializing DataLoaders...")
    train_loader, val_loader, in_norm, out_norm = get_dataloaders(
        file_path=DATA_PATH, 
        batch_size=BATCH_SIZE, 
        train_split=0.8
    )

    # Move the normalizers to the GPU to prevent crashes during validation
    in_norm = in_norm.to(device)
    out_norm = out_norm.to(device)

    # --- 3. Initialize Model, Loss, Optimizer, and Scheduler ---
    print("Initializing model and optimizer...")
    model = EMI_FNO(modes1=16, modes2=16, width=20, padding=8).to(device)
    
    criterion = H1Loss().to(device)
    
    # Using Adam optimizer as recommended by the phi-FEM-FNO methodology
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Scheduler: Reduces learning rate if validation loss plateaus
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

    # --- 4. Training Loop ---
    best_val_loss = float('inf')
    
    print("\nStarting Training Loop...")
    for epoch in range(1, EPOCHS + 1):
        epoch_start_time = time.time()
        
        # -- Training Phase --
        model.train()
        train_loss = 0.0
        
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            predictions = model(inputs)
            
            # Compute loss
            # Note: For strict phi-FEM-FNO implementation, you can later modify 
            # H1Loss to accept inputs[:, 0:1, :, :] (the mask) to zero out loss 
            # outside the domain of interest.
            loss = criterion(predictions, targets)
            
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
            
        train_loss /= len(train_loader.dataset)
        
        # -- Validation Phase --
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                
                predictions = model(inputs)

                # Decode back to physical units
                pred_physical = out_norm.decode(predictions)
                target_physical = out_norm.decode(targets)

                # Calculate the physical Mean Squared Error
                physical_mse = torch.mean((pred_physical - target_physical) ** 2)
                
                val_loss += physical_mse.item() * inputs.size(0)
                
        val_loss /= len(val_loader.dataset)
        
        # Step the scheduler based on validation loss
        scheduler.step(val_loss)
        
        # Calculate epoch duration
        epoch_duration = time.time() - epoch_start_time
        
        print(f"Epoch {epoch:03d}/{EPOCHS} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | Time: {epoch_duration:.2f}s")
        
        # -- Save Best Model --
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"  -> Saved new best model with Val Loss: {best_val_loss:.6f}")

    print("\nTraining Complete!")
    print(f"Best Validation Loss: {best_val_loss:.6f}")
    print(f"Model saved to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train_model()