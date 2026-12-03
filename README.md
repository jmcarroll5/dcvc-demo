# Deep Contextual Video Compression (DCVC) Demo

### Residual Coding:

Encode: (Current - Previous) -> Encoder -> Quantize
Decode: Latent -> Decoder -> Reconstruct Residual -> Add Previous

### RGB Conditional Coding
Encode: Concat(Current, Previous) -> Encoder -> Quantize
Decode: Concat(Decoded Features, Previous) -> Reconstruction

### Feature Conditional Coding

Encode: Concat(Current, Context) -> Encoder -> Quantize
Decode: Concat(Decoded Features, Context) -> Reconstruction

# Running the Project

### Dependencies

This project uses Python, PyTorch, and Matplotlib.

Install the required packages:

```bash
pip install torch matplotlib
```

### Dataset

To visualize an example of the generated video dataset:

```bash
python dataset.py
```

### Training

Each of the three models can be trained independently.

```bash
python train.py --model residual --epochs 50 --frames 8
python train.py --model rgb_conditional --epochs 50 --frames 8
python train.py --model feature_conditional --epochs 50 --frames 8
```

The following arguments can be used to configure training:

| Argument | Description | Default |
|---|---|---|
| `--model` | Coding architecture | rgb_conditional |
| `--epochs` | Number of training epochs | 20 |
| `--samples` | Number of training videos | 1000 |
| `--frames` | Number of frames per video | 4 |
| `--output` | Output checkpoint filename | Model name + .pth |

The training script automatically uses CUDA if available and otherwise uses the CPU.

Trained model weights are included in the repository, so training is not required to run the demonstration or evaluation.

To experiment with training without overwriting the included weights:

```bash
python train.py --model feature_conditional --epochs 3 --samples 100 --output demo_model.pth
```

### Demonstration

```bash
python demo.py
```

The demonstration encodes and reconstructs an unseen video using all three trained models. It displays the original and reconstructed frames and reports:

- PSNR
- Estimated bits per pixel (BPP)
- Encoding time
- Decoding time
- Total processing time

The visual comparison is saved as `comparison.png`.

### Evaluation

```bash
python evaluate.py
```

The evaluation compares all three architectures across 100 unseen videos containing 20 frames each.

The following comparisons are generated:

- Average PSNR
- Average estimated BPP
- Reconstruction quality over consecutive frames

The evaluation graphs are saved as `evaluation.png`.

## Recommended order to read for better understanding

1. `dataset.py` - Generates video sequences of a moving square against a randomly generated background.

2. `rgb_conditional.py` - Introduces the shared neural network architecture, encoding, decoding, quantization, and bitrate estimation.

3. `residual.py` - Modifies the RGB conditional architecture to explicitly encode and reconstruct the difference between frames.

4. `feature_conditional.py` - Extends RGB conditional coding with a learned feature extraction network to generate feature-domain context.

5. `train.py` - Trains the models using rate-distortion optimization and saves the learned parameters.

6. `demo.py` - Demonstrates encoding and decoding using the trained models and compares the reconstructed frames.

7. `evaluate.py` - Evaluates the architectures across multiple unseen video sequences and generates comparison graphs.
## References

### Research Paper

Li, J., Li, B., and Lu, Y. (2021).
[Deep Contextual Video Compression](https://arxiv.org/abs/2109.15047).
Advances in Neural Information Processing Systems (NeurIPS 2021).

This project is a simplified implementation of the residual, RGB conditional,
and feature conditional coding approaches discussed in the paper.

### Implementation Resources

- [PyTorch Documentation](https://docs.pytorch.org/docs/stable/index.html)
- [PyTorch Tutorials](https://docs.pytorch.org/tutorials/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
- [Python Documentation](https://docs.python.org/3/)
