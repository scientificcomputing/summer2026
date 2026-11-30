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
    """
    FNO with 3 input channels (mask, x, y) and 1 output channel (u).

    The padding is a FRACTION of the grid width (pad_frac), not a fixed number
    of pixels, so the padded region has the same physical size at every
    resolution. This is what lets one trained model be evaluated on finer grids.
    """
    def __init__(self, modes1=16, modes2=16, width=32, pad_frac=1/8, in_channels=3):
        super(EMI_FNO, self).__init__()
        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width
        self.pad_frac = pad_frac

        # 1. Lifting layer: input channels -> latent width
        self.p = nn.Conv2d(in_channels, self.width, 1)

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

    def padding_for(self, n: int) -> int:
        # The grid spacing is h = 1/(n-1), so the padded domain is (n + pad) * h long.
        # Keep that length equal to its value at 64 x 64, so each Fourier mode
        # means the same physical frequency at every resolution.
        target = (64 + round(self.pad_frac * 64)) / 63
        return max(1, int(round(target * (n - 1))) - n)

    def forward(self, x):
        pad = self.padding_for(x.shape[-1])
        size1, size2 = x.shape[-2] + pad, x.shape[-1] + pad
        if 2 * self.modes1 > size1 or self.modes2 > size2 // 2 + 1:
            raise ValueError(
                f"{self.modes1} x {self.modes2} modes do not fit a {x.shape[-2]} x {x.shape[-1]} grid "
                f"(padded to {size1} x {size2})."
            )

        # Lift the input
        x = self.p(x)

        # Pad the domain (the FFT assumes periodicity; u = x is not periodic)
        x = F.pad(x, [0, pad, 0, pad])

        # Apply the Fourier layers
        x = self.fourier_layers(x)

        # Remove the padding to restore original dimensions
        x = x[..., :-pad, :-pad]

        # Project down to the final voltage output
        return self.q(x)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable REAL parameters (a complex weight counts as 2)."""
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = EMI_FNO(modes1=16, modes2=16, width=32)
    for n in [32, 64, 128, 256]:
        out = model(torch.randn(2, 3, n, n))
        print(f"{n} x {n}: output {tuple(out.shape)}, padding {model.padding_for(n)} px")
    print(f"Parameters: {count_parameters(model):,}")
