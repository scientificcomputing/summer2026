import torch
import torch.nn as nn

class H1Loss(nn.Module):
    """
    Computes an approximation of the H1 error norm.
    It combines the standard L2 distance (Mean Squared Error) with the 
    L2 distance of the spatial gradients (computed via centered finite differences).
    """
    def __init__(self):
        super(H1Loss, self).__init__()

    def forward(self, pred, target):
        # 1. Calculate E_0: The standard L2 distance
        l2_loss = torch.mean((pred - target) ** 2)

        # 2. Calculate E_1: The H1 semi-norm
        # We use centered finite differences to approximate the derivatives along 
        # the X (width) and Y (height) axes for both the prediction and target.
        
        # Gradients along the X-axis
        pred_dx = (pred[..., :, 2:] - pred[..., :, :-2]) / 2.0
        target_dx = (target[..., :, 2:] - target[..., :, :-2]) / 2.0
        
        # Gradients along the Y-axis
        pred_dy = (pred[..., 2:, :] - pred[..., :-2, :]) / 2.0
        target_dy = (target[..., 2:, :] - target[..., :-2, :]) / 2.0
        
        # MSE of the spatial gradients
        h1_x_loss = torch.mean((pred_dx - target_dx) ** 2)
        h1_y_loss = torch.mean((pred_dy - target_dy) ** 2)
        
        # 3. Combine them for the final loss
        # Loss = E_0 + E_1_x + E_1_y
        total_loss = l2_loss + h1_x_loss + h1_y_loss
        
        return total_loss

if __name__ == "__main__":
    # Quick standalone test to ensure the math doesn't crash
    loss_fn = H1Loss()
    
    # Fake batch of 32 predictions and targets on a 128x128 grid
    dummy_pred = torch.randn(32, 1, 128, 128)
    dummy_target = torch.randn(32, 1, 128, 128)
    
    loss_value = loss_fn(dummy_pred, dummy_target)
    
    print("H1 Loss function successfully calculated!")
    print(f"Computed Loss Value: {loss_value.item():.4f}")