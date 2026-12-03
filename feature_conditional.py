import torch
import torch.nn as nn


class FeatureConditionalCodec(nn.Module):

    def __init__(self):
        super().__init__()

        self.log_scale = nn.Parameter(torch.zeros(1, 8, 1, 1))

        # extract 16 learned feature channels from prev rgb frame
        # both convolutions maintain 64x64 resolution
        self.feature_extractor = nn.Sequential(
            # 3x64x64 -> 16x64x64
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),

            # 16x64x64 -> 16x64x64
            nn.Conv2d(16, 16, 3, padding=1)
        )

        # 19 input channels because 3 rgb channels and 16 context channels
        #19x64x64 -> 32x32x32
        self.encoder = nn.Sequential(
            nn.Conv2d(19, 32, 4, stride=2, padding=1),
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

        # 48 channels because 32 decoded feature channels + 16 context
        self.reconstruction = nn.Sequential(
            nn.Conv2d(48, 32, 3, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 3, 3, padding=1),
            nn.Sigmoid()
        )

    def encode(self, current, previous):
        # extract context from previous frame
        context = self.feature_extractor(previous)

        # concatenate rgb frame with context
        combined = torch.cat([current, context], dim=1)
        latent = self.encoder(combined)

        return latent

    def decode(self, latent, previous):
        context = self.feature_extractor(previous)

        features = self.decoder(latent)

        # combine 32 decoded channels with 16 learned context channels
        combined = torch.cat([features, context], dim=1)
        reconstructed = self.reconstruction(combined)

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

    model = FeatureConditionalCodec()

    reconstructed, latent = model(current, previous)

    print("Previous:", previous.shape)
    print("Current:", current.shape)
    print("Latent:", latent.shape)
    print("Reconstructed:", reconstructed.shape)