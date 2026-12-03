import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import math

from dataset import GeneratedVideoDataset
from rgb_conditional import RGBConditionalCodec
from residual import ResidualCodec
from feature_conditional import FeatureConditionalCodec

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# generate 100 new videos with 20 frames each
dataset = GeneratedVideoDataset(
    num_samples=100,
    seed=10000,
    num_frames=20

)

# init each approach
models = {
    "residual": ResidualCodec(),
    "rgb_conditional": RGBConditionalCodec(),
    "feature_conditional": FeatureConditionalCodec()
}

results = {}

for name, model in models.items():
    print(f"Evaluating {name} on {device}...")

    # load parameters
    model.load_state_dict(
        torch.load(f"{name}.pth", map_location=device)
    )

    model.to(device)
    model.eval()

    psnr_values = []
    bpp_values = []

    frame_psnr = [0.0] * (dataset.num_frames - 1)

    with torch.no_grad():
        #evaluate every video in the dataset
        for index in range(len(dataset)):
            sample = dataset[index]
            video = sample.to(device)

            # use first frame as initial reference
            previous = video[0].unsqueeze(0)

            #encode and decode the remaining frames
            for t in range(1, len(video)):

                current = video[t].unsqueeze(0)

                # run the codec
                reconstructed, quantized_latent = model(
                    current, previous
                )

                #calculate error
                mse = F.mse_loss(reconstructed, current).item()

                psnr = -10 * math.log10(max(mse, 1e-12))

                bpp = model.estimate_bpp(
                    quantized_latent,
                    current.shape[2],
                    current.shape[3]
                ).item()

                psnr_values.append(psnr)
                bpp_values.append(bpp)

                frame_psnr[t - 1] += psnr

                previous = reconstructed



    results[name] = {
        "psnr": sum(psnr_values) / len(psnr_values),
        "bpp": sum(bpp_values) / len(bpp_values),
        "frame_psnr": [
            value / len(dataset) for value in frame_psnr
        ]
    }

    print(f"\n{name}")
    print(f"Average PSNR: {results[name]['psnr']:.2f} dB")
    print(f"Average Estimated BPP: {results[name]['bpp']:.4f}")

# Generate comparison graphs
names = ["Residual", "RGB Conditional", "Feature Conditional"]

psnr = [result["psnr"] for result in results.values()]
bpp = [result["bpp"] for result in results.values()]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Average PSNR
axes[0].bar(names, psnr)
axes[0].set_title("Average PSNR")
axes[0].set_ylabel("PSNR (dB)")
axes[0].tick_params(axis="x", rotation=20)

# Average BPP
axes[1].bar(names, bpp)
axes[1].set_title("Average Estimated BPP")
axes[1].set_ylabel("Bits per pixel")
axes[1].tick_params(axis="x", rotation=20)

# Error propagation
for name, result in results.items():
    axes[2].plot(
        range(1, dataset.num_frames),
        result["frame_psnr"],
        marker="o",
        label=name
    )

axes[2].set_title("Reconstruction Quality Over Time")
axes[2].set_xlabel("Frame")
axes[2].set_ylabel("PSNR (dB)")
axes[2].set_xticks(range(1, dataset.num_frames, 2))
axes[2].legend()
axes[2].grid()

plt.tight_layout()
plt.savefig("evaluation.png", dpi=150)
plt.show()

# python evaluate.py