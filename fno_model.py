import torch
import torch.nn as nn
import torch.nn.functional as F

class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super(SpectralConv2d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1 
        self.modes2 = modes2

        self.scale = (1 / (in_channels * out_channels))
        # Changed torch.rand to torch.randn for standard normal distribution
        self.weights1 = nn.Parameter(self.scale * torch.randn(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(self.scale * torch.randn(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))

    def compl_mul2d(self, input, weights):
        # Complex multiplication using Einstein summation
        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        
        # Compute the 2D Real Fast Fourier Transform
        x_ft = torch.fft.rfft2(x)

        # Initialize the output tensor in the frequency domain
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-2), x.size(-1)//2 + 1, dtype=torch.cfloat, device=x.device)

        # Multiply the relevant low-frequency modes by the learnable complex weights
        out_ft[:, :, :self.modes1, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, :self.modes1, :self.modes2], self.weights1)
        out_ft[:, :, -self.modes1:, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, -self.modes1:, :self.modes2], self.weights2)

        # Return to the spatial domain using the Inverse 2D Real FFT
        x = torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))
        return x

class FourierLayer(nn.Module):
    def __init__(self, channels, modes1, modes2):
        super(FourierLayer, self).__init__()
        # The Global Path (Fourier)
        self.spectral_conv = SpectralConv2d(channels, channels, modes1, modes2)
        # The Local Path (Bias / Bypass)
        self.w = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        x1 = self.spectral_conv(x)
        x2 = self.w(x)
        x = x1 + x2
        x = F.gelu(x)
        return x

class EMI_FNO(nn.Module):
    def __init__(self, modes1=16, modes2=16, width=20, padding=8):
        super(EMI_FNO, self).__init__()
        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width
        self.padding = padding 

        # 1. Lifting layer: 3 input channels (mask, x, y) -> latent width
        self.p = nn.Conv2d(3, self.width, 1)

        # 2. Four sequential Fourier layers
        self.fourier_layers = nn.Sequential(
            FourierLayer(self.width, self.modes1, self.modes2),
            FourierLayer(self.width, self.modes1, self.modes2),
            FourierLayer(self.width, self.modes1, self.modes2),
            FourierLayer(self.width, self.modes1, self.modes2)
        )

        # 3. Projection layer: latent width -> 128 -> 1 target channel
        self.q = nn.Sequential(
            nn.Conv2d(self.width, 128, 1),
            nn.GELU(),
            nn.Conv2d(128, 1, 1)
        )

    def forward(self, x):
        # Lift the input
        x = self.p(x)

        # Pad the domain to mitigate the Gibbs phenomenon at the boundaries
        x = F.pad(x, [0, self.padding, 0, self.padding])

        # Apply the Fourier layers
        x = self.fourier_layers(x)

        # Remove the padding to restore original dimensions
        x = x[..., :-self.padding, :-self.padding]

        # Project down to the final voltage output
        x = self.q(x)

        return x

if __name__ == "__main__":
    # Quick standalone test to ensure tensor shapes flow through correctly
    model = EMI_FNO(modes1=16, modes2=16, width=20, padding=8)
    
    # Simulating a batch of 32 samples with 3 channels on a 128x128 grid
    dummy_input = torch.randn(32, 3, 128, 128)
    dummy_output = model(dummy_input)
    
    print("Model successfully processed input!")
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {dummy_output.shape}")