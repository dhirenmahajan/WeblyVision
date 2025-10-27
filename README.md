# Webly Supervised Fine-Grained Image Recognition System

This project implements a webly supervised fine-grained image recognition system that highlights advanced machine learning techniques for handling noisy web data. This app is made by Dhiren Mahajan to demonstrate practical deep learning engineering.

## Project Overview

- Real-world focus: trains on large, uncurated datasets that mirror the messy conditions of production data.
- Attention-driven architectures: integrates multiple attention mechanisms to surface subtle visual details.
- Noise-aware training: combines curriculum learning and label smoothing to cope with unreliable labels.
- Full evaluation loop: includes metrics, demo interfaces, and visualization hooks.

## Datasets

- WebFG-496: about 53k images across bird, aircraft, and car subsets.
- WebiNat-5089: more than one million images covering over five thousand categories.

## Architecture Highlights

1. Data preprocessing pipeline that applies augmentation, confidence filtering, and curriculum sampling.
2. CNN, Transformer, and hybrid backbones augmented with CBAM, SE blocks, and fine-grained attention.
3. Trainer that combines noise-aware losses, scheduler warm restarts, and progress tracking.
4. Evaluation utilities that report accuracy, calibration, and class-wise breakdowns.

## Quick Start

```bash
pip install -r requirements.txt
python train.py --dataset webinat --model_type efficientnet_attention --epochs 100
streamlit run demo/streamlit_app.py
```

## Project Structure

```
|--- data/          # Dataset utilities and sample generation
|--- demo/          # Streamlit and Gradio demos
|--- evaluation/    # Metrics and evaluation helpers
|--- models/        # Attention-based model definitions
|--- training/      # Training loops and utilities
|--- notebooks/     # Exploratory analysis notebooks
|--- configs/       # Configuration files
|--- requirements.txt
`--- README.md
```

## References

- Webly Supervised Fine-Grained Recognition: Benchmark Datasets and An Approach (arXiv:2108.02399)
- WebFG-496 and WebiNat-5089 datasets
