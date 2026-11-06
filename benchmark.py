import torch
import time
import numpy as np
import os

from fno_model import EMI_FNO
from dataset import get_dataloaders

def benchmark_model():
    # --- 1. Setup ---
    MODEL_PATH = "best_emi_fno_model.pth"
    DATA_PATH = "digicells_fno_dataset.npz"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Benchmarking FNO on device: {device}")

    # --- 2. Load Data ---
    print("Loading a single sample for inference...")
    # Batch size 1 simulates real-world sequential predictions
    _, val_loader, _, _ = get_dataloaders(
        file_path=DATA_PATH, 
        batch_size=1, 
        train_split=0.8
    )
    
    inputs, _ = next(iter(val_loader))
    inputs = inputs.to(device)

    # --- 3. Load Model ---
    model = EMI_FNO(modes1=16, modes2=16, width=20, padding=8).to(device)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
        print("Loaded trained model weights.")
    else:
        print("Warning: Trained weights not found. Benchmarking with random initialization.")
    model.eval()

    # --- 4. Warm-up Phase ---
    # PyTorch allocates memory dynamically. The first few runs are always slower.
    print("Warming up model...")
    with torch.no_grad():
        for _ in range(10):
            _ = model(inputs)
            if device.type == 'cuda':
                torch.cuda.synchronize()

    # --- 5. Benchmarking Phase ---
    NUM_RUNS = 100
    times = []
    
    print(f"Running {NUM_RUNS} inference iterations...")
    with torch.no_grad():
        for _ in range(NUM_RUNS):
            start_time = time.perf_counter()
            
            _ = model(inputs)
            
            # GPU synchronization ensures we don't stop the timer before the GPU finishes
            if device.type == 'cuda':
                torch.cuda.synchronize()
                
            end_time = time.perf_counter()
            times.append((end_time - start_time) * 1000) # Convert to milliseconds

    # --- 6. Results and Speedup Calculation ---
    avg_time_ms = np.mean(times)
    std_time_ms = np.std(times)
    
    print("\n" + "="*50)
    print("            PERFORMANCE BENCHMARK")
    print("="*50)
    print(f"Hardware:                   {device.type.upper()}")
    print(f"FNO Average Inference Time: {avg_time_ms:.3f} ms")
    print(f"FNO Standard Deviation:     {std_time_ms:.3f} ms")
    
    # Provide a placeholder for the user's FEniCSx solve time
    fenicsx_est_time_ms = 55.0
    
    print("\n--- Speedup Comparison ---")
    print(f"Assumed FEniCSx solve time: {fenicsx_est_time_ms:.1f}")
    print(f"Estimated Speedup Factor:   {fenicsx_est_time_ms / avg_time_ms:,.0f}x faster")
    print("="*50)
    print("Note: To get your exact speedup, time a single run of your emi_passive.py")
    print("script and replace 'fenicsx_est_time_ms' in this code with your actual time.")

if __name__ == "__main__":
    benchmark_model()
