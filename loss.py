import torch
import torch.nn as nn
import torch.nn.functional as F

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
        # Pad the spatial dimensions by 1 on all sides to maintain the original tensor shape 
        # after the finite difference operation.
        pred_pad = F.pad(pred, (1, 1, 1, 1), mode='replicate')
        target_pad = F.pad(target, (1, 1, 1, 1), mode='replicate')
        
        # Gradients along the X-axis
        pred_dx = (pred_pad[..., :, 2:] - pred_pad[..., :, :-2]) / 2.0
        target_dx = (target_pad[..., :, 2:] - target_pad[..., :, :-2]) / 2.0
        
        # Gradients along the Y-axis
        pred_dy = (pred_pad[..., 2:, :] - pred_pad[..., :-2, :]) / 2.0
        target_dy = (target_pad[..., 2:, :] - target_pad[..., :-2, :]) / 2.0
        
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