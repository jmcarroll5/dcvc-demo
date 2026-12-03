# dcvc-demo
simplified implementation of Deep Contextual Video Compression (DCVC)


### Residual Coding:

Encode: (Current - Previous) -> Encoder -> Quantize
Decode: Latent -> Decoder -> Reconstruct Residual -> Add Previous

### RGB Conditional Coding
Encode: Concat(Current, Previous) -> Encoder -> Quantize
Decode: Concat(Decoded Features, Previous) -> Reconstruction

### Feature Conditional Coding

Encode: Concat(Current, Context) -> Encoder -> Quantize
Decode: Concat(Decoded Features, Context) -> Reconstruction