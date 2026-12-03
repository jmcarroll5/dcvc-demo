import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import GeneratedVideoDataset
from rgb_conditional import RGBConditionalCodec
from feature_conditional import FeatureConditionalCodec

import argparse
from residual import ResidualCodec

# use cuda if available
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# parse args
parser = argparse.ArgumentParser()
parser.add_argument(
    "--model",
    choices=["rgb_conditional", "residual", "feature_conditional"],
    default="rgb_conditional"
)
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--samples", type=int, default=1000)
parser.add_argument("--frames", type=int, default=4)
parser.add_argument("--output", type=str, default=None)
args = parser.parse_args()


# Training settings
epochs = args.epochs
batch_size = 32
learning_rate = 0.001
lambda_rd = 512

# create dataset
dataset = GeneratedVideoDataset(
    num_samples=args.samples,
    seed=0,
    num_frames = args.frames
)
# divide dataset into batches
loader = DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=True
)

# Initialize selected model
if args.model == "residual":
    model = ResidualCodec().to(device)
elif args.model == "feature_conditional":
    model = FeatureConditionalCodec().to(device)
else:
    model = RGBConditionalCodec().to(device)

# Adaptive Moment Estimation (adam) updates learnable parameters
# uses gradients that were calculated during backpropogation
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=learning_rate
)

output = args.output or f"{args.model}.pth"

# Training
for epoch in range(epochs):
    model.train()

    total_loss = 0
    total_mse = 0
    total_bpp = 0

    for batch in loader:
        videos = batch.to(device)

        # clear gradients
        optimizer.zero_grad()

        # Assume the first frame is available
        previous = videos[:, 0]

        loss = 0
        mse_sum = 0
        bpp_sum = 0

        # Compress the remaining frames
        for t in range(1, videos.shape[1]):
            # current frame from every video in the batch
            current = videos[:, t]

            # call models forward function to encode, quantize, and reconstruct current frame
            reconstructed, quantized_latent = model(
                current, previous
            )

            # Reconstruction error
            mse = F.mse_loss(reconstructed, current)

            # Estimated bitrate
            bpp = model.estimate_bpp(
                quantized_latent, current.shape[2], current.shape[3]
            )

            # Rate-distortion loss
            loss += lambda_rd * mse + bpp

            mse_sum += mse.item()
            bpp_sum += bpp.item()

            # Use the reconstructed frame as reference.
            previous = reconstructed.detach()

        # exclude initial reference frame
        num_frames = videos.shape[1] - 1

        loss = loss / num_frames

        # back propogate, calculate gradients for model parameters
        loss.backward()
        # update the parameter using the gradients
        optimizer.step()

        total_loss += loss.item()
        total_mse += mse_sum / num_frames
        total_bpp += bpp_sum / num_frames

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Loss: {total_loss / len(loader):.4f} | "
        f"MSE: {total_mse / len(loader):.6f} | "
        f"Estimated BPP: {total_bpp / len(loader):.4f}"
    )

    torch.save(
        model.state_dict(),
        output
    )

print("Training complete.")

# I trained the current models using:
# python train.py --model residual --epochs 50 --frames 8 && \
# python train.py --model rgb_conditional --epochs 50 --frames 8 && \
# python train.py --model feature_conditional --epochs 50 --frames 8