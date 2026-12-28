# Automatic Image Colorization

Image processing course project (Group P17): colorizing grayscale images with a CNN that
combines global and local image features, following Iizuka et al.,
*"Let there be Color!"* (SIGGRAPH 2016), with an added VGG-16 perceptual loss.

**Team:** Ranvijay Tanwar, Rishabh Sharma, Sambhav Jain

## How it works

- Input is the L (lightness) channel of an image in L\*a\*b\* space; the network predicts the two color channels.
- A low-level network feeds a global branch (scene context) and a mid-level branch (local detail), joined in a fusion layer.
- Loss = color MSE + classification loss (weight 1/300) + VGG-16 perceptual loss (weight 0.01).
- Dataset: STL-10, 96×96 images, downloaded by the script.

## Files

| File | What it is |
|---|---|
| `implementation.py` | Training and visual evaluation script (April 2026) |
| `implementation_og.py` | Rewrite dated May 2026, same model: color conversion on the GPU, current torchvision weights API |

## Run

```bash
pip install torch torchvision kornia scikit-image matplotlib numpy Pillow
python implementation.py
```

`implementation_og.py` uses data loader workers without an `if __name__ == "__main__":` guard,
so on Windows set `num_workers=0` before running it.

A GPU is recommended. The script trains for 10 epochs and then plots grayscale input,
predicted color and ground truth for four test images.
