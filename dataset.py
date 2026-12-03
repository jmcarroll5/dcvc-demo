import torch
from torch.utils.data import Dataset

class GeneratedVideoDataset(Dataset):
    def __init__(self, num_samples=1000, seed=0, num_frames=4):
        self.num_samples = num_samples
        self.seed = seed
        self.num_frames = num_frames

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        generator = torch.Generator()
        generator.manual_seed(self.seed + index)

        # 8x8 RGB background with pixel values between 0.3 and 0.5
        background = 0.3 + 0.2 * torch.rand(3, 8, 8, generator=generator)
        background = background.repeat_interleave(8, dim=1)
        background = background.repeat_interleave(8, dim=2)

        # random square color
        color = torch.rand(3, 1, 1, generator=generator)

        # square movement
        dx = 10
        dy = 7

        # randomly select square start position
        x = torch.randint(0, 21, (1,), generator=generator).item()
        y = torch.randint(0, 30, (1,), generator=generator).item()

        frames = []

        for i in range(self.num_frames):
            frame = background.clone()

            # Draw square
            frame[:, y:y+20, x:x+20] = color

            frames.append(frame)

            # Reverse direction at the image boundaries.
            if x + dx < 0 or x + dx > 44:
                dx = -dx
            if y + dy < 0 or y + dy > 44:
                dy = -dy
            # move square
            x += dx
            y += dy

        return torch.stack(frames)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    dataset = GeneratedVideoDataset()
    video = dataset[0]

    fig, axes = plt.subplots(1, 4, figsize=(10, 3))

    for i in range(4):
        axes[i].imshow(video[i].permute(1, 2, 0))
        axes[i].set_title(f"Frame {i}")
        axes[i].axis("off")

    plt.tight_layout()
    plt.show()

# python dataset.py