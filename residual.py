import torch
import torch.nn as nn


class ResidualCodec(nn.Module):

    def __init__(self):
        super().__init__()

        self.log_scale = nn.Parameter(torch.zeros(1, 8, 1, 1))

        self.encoder = nn.Sequential(
            # 3 channels because we encode the difference between frames
            nn.Conv2d(3, 32, 4, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 32, 4, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 8, 4, stride=2, padding=1)
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(8, 32, 4, stride=2, padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(32, 32, 4, stride=2, padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(32, 32, 4, stride=2, padding=1),
            nn.ReLU()
        )

        # 32 channels because we do not concatenate the previous frame with the decoded features
        self.reconstruction = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 3, 3, padding=1),
        )

    def encode(self, current, previous):
        # difference between current and previous frame
        residual = current - previous
        # encode the residual
        latent = self.encoder(residual)

        return latent

    def decode(self, latent, previous):
        features = self.decoder(latent)
        # reconstruct the residual
        residual = self.reconstruction(features)

        # add the reconstructed residual to the prev frame, and keep values between 0 and 1
        reconstructed = torch.clamp(previous + residual, 0.0, 1.0)

        return reconstructed

    def forward(self, current, previous):
        latent = self.encode(current, previous)
        quantized_latent = self.quantize(latent)
        reconstructed = self.decode(quantized_latent, previous)

        return reconstructed, quantized_latent


    def quantize(self, latent):
        rounded = torch.round(latent)

        if self.training:
            return latent + (rounded - latent).detach()

        return rounded

    def estimate_bpp(self, latent, height, width):
        scale = self.log_scale.exp().clamp(min=0.05)

        upper = torch.sigmoid((latent + 0.5) / scale)
        lower = torch.sigmoid((latent - 0.5) / scale)

        probability = (upper - lower).clamp(min=1e-9)

        bits = -torch.log2(probability).sum()

        return bits / (latent.shape[0] * height * width)


if __name__ == "__main__":
    from dataset import GeneratedVideoDataset

    dataset = GeneratedVideoDataset()
    video = dataset[0]

    previous = video[0].unsqueeze(0)
    current = video[1].unsqueeze(0)

    model = ResidualCodec()

    reconstructed, latent = model(current, previous)

    print("Previous:", previous.shape)
    print("Current:", current.shape)
    print("Latent:", latent.shape)
    print("Reconstructed:", reconstructed.shape)