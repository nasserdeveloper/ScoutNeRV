# ScoutNeRV: Rapid Encoding of Grid-Based Video INRs via ScoutNet

ScoutNeRV is a fast-initialization framework for implicit neural representation (INR)
based video compression. It replaces the standard random-initialization strategy of
HiNeRV-style models with a content-adaptive initialization, using a lightweight
classifier network (ScoutNet) and a memory bank of pre-trained, domain-specific
expert models.

By retrieving a frozen expert model that matches the semantic domain of the input
video (e.g. animation, news, sport), ScoutNeRV drastically reduces the number of
fine-tuning epochs required to reach high-quality reconstruction, compared to
training a HiNeRV model from scratch.

## Key Results

- Epoch-0 PSNR improvement of up to **+19.51 dB** over standard random initialization
  (animation domain).
- After only 10 fine-tuning epochs, ScoutNeRV reaches **32.14 dB** PSNR versus
  **26.45 dB** for standard HiNeRV.
- Up to **10x reduction** in required fine-tuning epochs (from ~300 to ~30) while
  maintaining competitive rate-distortion performance.

## Method Overview

1. A small number of sampled frames are extracted from the input video.
2. ScoutNet, a lightweight CNN-based classifier, processes these frames and predicts
   the most likely content domain.
3. The corresponding frozen expert model is retrieved from the memory bank.
4. The retrieved model's hierarchical feature grids and decoder parameters are used
   to initialize the HiNeRV-style encoder.
5. A short fine-tuning phase adapts the model to the specific input video.

## Repository Structure

