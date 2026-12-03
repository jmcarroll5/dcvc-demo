import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import math
import time
from dataset import GeneratedVideoDataset
from rgb_conditional import RGBConditionalCodec
from residual import ResidualCodec
from feature_conditional import FeatureConditionalCodec

device = torch.device("cpu")

# Load all three trained models
models = {
    "rgb_conditional": RGBConditionalCodec(),
    "residual": ResidualCodec(),
    "feature_conditional": FeatureConditionalCodec()
}

# load parameters for each model
for name, model in models.items():
    model.load_state_dict(
        torch.load(f"{name}.pth", map_location=device)
    )
    model.to(device)
    # enable evaluation mode
    model.eval()


# Generate a new video
dataset = GeneratedVideoDataset(
    num_samples=100,
    seed=10000
)

# select first video from test dataset
video = dataset[0].to(device)

results = {}

# Test each one, and disable gradient tracking
with torch.no_grad():
    for name, model in models.items():

        print(f"\n{name}")

        #assume first frame is available
        # add batch dimension 1,3,64,64 (Num_Frames, Channels, Height, Width)
        previous = video[0].unsqueeze(0)
        reconstructed_frames = [video[0]]

        total_bpp = 0
        total_psnr = 0
        total_encoding_time = 0
        total_decoding_time = 0

        for t in range(1, len(video)):
            current = video[t].unsqueeze(0)

            #start timer for encode and quantization time
            encoding_start = time.perf_counter()

            latent = model.encode(current, previous)
            quantized_latent = model.quantize(latent)

            #stop timer
            encoding_time = time.perf_counter() - encoding_start

            #start timer for decoding and reconstruction time
            decoding_start = time.perf_counter()

            reconstructed = model.decode(quantized_latent, previous)

            #stop timer
            decoding_time = time.perf_counter() - decoding_start

            mse = F.mse_loss(
                reconstructed, current
            ).item()

            psnr = -10 * math.log10(max(mse, 1e-12))

            bpp = model.estimate_bpp(
                quantized_latent, 64, 64
            ).item()

            total_psnr += psnr
            total_bpp += bpp
            total_encoding_time += encoding_time
            total_decoding_time += decoding_time

            print(
                f"Frame {t} | "
                f"PSNR: {psnr:.2f} dB | "
                f"BPP: {bpp:.4f}"
                f"Encode: {encoding_time * 1000:.3f} ms | "
                f"Decode: {decoding_time * 1000:.3f} ms"
            )

            reconstructed_frames.append(
                reconstructed.squeeze(0)
            )

            previous = reconstructed

        num_frames = len(video) - 1

        average_encoding_time = total_encoding_time / num_frames
        average_decoding_time = total_decoding_time / num_frames
        average_processing_time = (average_encoding_time + average_decoding_time)

        print(f"Average PSNR: {total_psnr / num_frames:.2f}")
        print(f"Average Estimated BPP: {total_bpp / num_frames:.4f}")
        print(f"Average Encoding: {average_encoding_time * 1000:.3f} ms")
        print(f"Average Decoding: {average_decoding_time * 1000:.3f} ms")
        print(f"Average Processing: {average_processing_time * 1000:.3f} ms")

        results[name] = reconstructed_frames

# Display the original and reconstructed frames
rows = {
    "Original": video,
    "RGB Conditional": results["rgb_conditional"],
    "Residual": results["residual"],
    "Feature Conditional": results["feature_conditional"]
}

fig, axes = plt.subplots(
    len(rows), len(video), figsize=(12, 9)
)

for row, (name, frames) in enumerate(rows.items()):
    for i, frame in enumerate(frames):

        axes[row, i].imshow(frame.permute(1, 2, 0))
        axes[row, i].set_title(f"{name} {i}")
        axes[row, i].axis("off")

plt.tight_layout()
plt.savefig("comparison.png", dpi=150)
plt.show()

# python demo.py