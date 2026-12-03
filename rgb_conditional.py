import torch # tensor operations
import torch.nn as nn #provides neural network components

# subclass of nn.Module, base class for PyTorch neural networks
class RGBConditionalCodec(nn.Module):

    def __init__(self):
        super().__init__()

        # 1 learnable parameter for each of the 8 channels  (batch, channels, height, width)
        self.log_scale = nn.Parameter(torch.zeros(1, 8, 1, 1))

        # encode current and previous RGB frames (6 total channels) into smaller latent representation
        self.encoder = nn.Sequential(
            # convolution 1: 6 input channels, 32 filters it learns and outputs, 4x4 pixel sliding window, hops 2 pixels at a time,
            nn.Conv2d(6, 32, 4, stride=2, padding=1),
            # Rectified Linear Unit: max(0,x), Introduces nonlinearity to learn more complex features
            nn.ReLU(),

            # convolution 2: 32x32 -> 16x16
            nn.Conv2d(32, 32, 4, stride=2, padding=1),
            nn.ReLU(),

            # convolution 3 16x16 -> 8x8
            nn.Conv2d(32, 8, 4, stride=2, padding=1)
            #no ReLU so the latent can contain positive and negative values
        )

        # opposite of encoder, converts 8x8x8 input back to 32x64x64
        self.decoder = nn.Sequential(
            # 8x8x8 -> 32x16x16
            nn.ConvTranspose2d(8, 32, 4, stride=2, padding=1),
            nn.ReLU(),

            # 32x16x16 -> 32x32x32
            nn.ConvTranspose2d(32, 32, 4, stride=2, padding=1),
            nn.ReLU(),

            # 32x32x32 -> 32x64x64
            nn.ConvTranspose2d(32, 32, 4, stride=2, padding=1),
            # has ReLU because it will be passed into reconstruction
            nn.ReLU()
        )

        # converts learned features into RGB image
        self.reconstruction = nn.Sequential(
            # convolution 1 combines 32 decoded feature channels and 3 channels using learned filters.
            # stride 1 maintains the resolution
            # decoded features: 32x64x64
            # previous RGB frame: 3x64x64
            # combined input: 35x64x64
            # output: 32x64x64
            nn.Conv2d(35, 32, 3, padding=1),
            nn.ReLU(),

            # convolution 2 converts features into rgb channels
            # 32x64x64 -> 3x64x64
            nn.Conv2d(32, 3, 3, padding=1),
            # converts real valued input into a value between 0 and 1
            nn.Sigmoid()
        )

    #encodes 64x64 image
    def encode(self, current, previous):
        # concatenate two RGB frames with channel dimension (6 channels total: 3 from previous and 3 from current)
        combined = torch.cat([current, previous], dim=1)
        # 8x8x8 representation
        latent = self.encoder(combined)

        return latent

    def decode(self, latent, previous):
        # upsample latent to 32x64x64
        features = self.decoder(latent)

        # combines with previous rgb frame 35x64x64
        combined = torch.cat([features, previous], dim=1)
        # outputs the reconstructed frame 3x64x64
        reconstructed = self.reconstruction(combined)

        return reconstructed

    # defines what happens when passing inputs into neural network in pytorch
    # automatically called when calling model(...)
    def forward(self, current, previous):
        latent = self.encode(current, previous)
        quantized_latent = self.quantize(latent)
        reconstructed = self.decode(quantized_latent, previous)

        return reconstructed, quantized_latent


    #quantize by rounding to discrete values
    def quantize(self, latent):
        rounded = torch.round(latent)

        # if training return rounded value, but detach rounding correction
        if self.training:
            return latent + (rounded - latent).detach()

        return rounded

    def estimate_bpp(self, latent, height, width):
        scale = self.log_scale.exp().clamp(min=0.05)

        #probability of latent value
        upper = torch.sigmoid((latent + 0.5) / scale)
        lower = torch.sigmoid((latent - 0.5) / scale)

        probability = (upper - lower).clamp(min=1e-9)

        #convert to bits
        bits = -torch.log2(probability).sum()

        # bits / (batch size x height x width)
        return bits / (latent.shape[0] * height * width)


if __name__ == "__main__":
    from dataset import GeneratedVideoDataset

    dataset = GeneratedVideoDataset()
    video = dataset[0]

    previous = video[0].unsqueeze(0)
    current = video[1].unsqueeze(0)

    model = RGBConditionalCodec()

    reconstructed, latent = model(current, previous)

    print("Previous:", previous.shape)
    print("Current:", current.shape)
    print("Latent:", latent.shape)
    print("Reconstructed:", reconstructed.shape)