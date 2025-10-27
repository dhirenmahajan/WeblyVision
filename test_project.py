#!/usr/bin/env python3
"""
Test script to verify the Webly Supervised Fine-Grained Image Recognition project.
The diagnostics are intentionally verbose so a future engineer can follow the story.
"""

import sys
from pathlib import Path


def test_imports():
    """Test if all required modules can be imported."""
    print("Testing imports...")

    try:
        # Core ML libraries
        import torch  # noqa: F401
        import torch.nn as nn  # noqa: F401
        import torchvision  # noqa: F401
        import numpy as np  # noqa: F401
        import pandas as pd  # noqa: F401
        import matplotlib.pyplot as plt  # noqa: F401
        import seaborn as sns  # noqa: F401
        print("PASS: Core ML libraries imported successfully.")

        # Project modules
        from data.data_loader import WeblySupervisedDataset, WeblySupervisedDataLoader  # noqa: F401
        from models.attention_models import create_model, EfficientNetWithAttention  # noqa: F401
        from training.trainer import AdvancedWeblySupervisedTrainer  # noqa: F401
        from evaluation.metrics import FineGrainedMetrics  # noqa: F401
        print("PASS: Project modules imported successfully.")

        # Demo libraries
        import streamlit  # noqa: F401
        import gradio  # noqa: F401
        import plotly  # noqa: F401
        print("PASS: Demo libraries imported successfully.")

        return True

    except ImportError as err:
        print(f"FAIL: Import error: {err}")
        return False


def test_data_loader():
    """Test data loader functionality."""
    print("\nTesting data loader...")

    try:
        from data.data_loader import create_sample_data, WeblySupervisedDataset

        create_sample_data("./test_data", num_samples=100)
        dataset = WeblySupervisedDataset(
            data_dir="./test_data",
            split="train",
            dataset_name="webinat",
            noise_handling=True,
        )

        print(f"PASS: Dataset created with {len(dataset)} samples.")
        print(f"PASS: Number of classes detected: {dataset.num_classes}.")

        image, label, _ = dataset[0]
        print(f"PASS: Sample loaded - image shape {image.shape}, label {label}.")

        return True

    except Exception as err:  # pylint: disable=broad-except
        print(f"FAIL: Data loader error: {err}")
        return False


def test_model_creation():
    """Test model creation."""
    print("\nTesting model creation...")

    try:
        from models.attention_models import create_model

        model_types = ["efficientnet_attention", "vit_attention", "hybrid_attention"]
        for model_type in model_types:
            _ = create_model(
                model_type=model_type,
                num_classes=100,
                pretrained=False,
            )
            print(f"PASS: {model_type} model created successfully.")

        return True

    except Exception as err:  # pylint: disable=broad-except
        print(f"FAIL: Model creation error: {err}")
        return False


def test_training_components():
    """Test training components."""
    print("\nTesting training components...")

    try:
        from training.trainer import AdvancedWeblySupervisedTrainer
        from models.attention_models import create_model

        model = create_model("efficientnet_attention", num_classes=100, pretrained=False)
        _ = AdvancedWeblySupervisedTrainer(
            model=model,
            num_classes=100,
            device="cpu",
            use_wandb=False,
        )

        print("PASS: Trainer instantiated successfully.")
        return True

    except Exception as err:  # pylint: disable=broad-except
        print(f"FAIL: Training components error: {err}")
        return False


def test_evaluation():
    """Test evaluation components."""
    print("\nTesting evaluation components...")

    try:
        import torch
        from evaluation.metrics import FineGrainedMetrics

        metrics = FineGrainedMetrics(num_classes=100)

        predictions = torch.randint(0, 100, (10,))
        targets = torch.randint(0, 100, (10,))
        probabilities = torch.randn(10, 100)
        probabilities = torch.softmax(probabilities, dim=1)

        metrics.update(predictions, targets, probabilities)
        results = metrics.compute_metrics()

        print(f"PASS: Evaluation metrics computed ({len(results)} metrics collected).")
        return True

    except Exception as err:  # pylint: disable=broad-except
        print(f"FAIL: Evaluation error: {err}")
        return False


def test_demo_creation():
    """Test demo creation."""
    print("\nTesting demo creation...")

    try:
        expected_files = [
            Path("demo/streamlit_app.py"),
            Path("demo/gradio_app.py"),
        ]

        for demo_file in expected_files:
            if demo_file.exists():
                print(f"PASS: Located {demo_file}.")
            else:
                print(f"FAIL: Missing {demo_file}.")
                return False

        import demo.gradio_app  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import

        print("PASS: Demo modules imported without issues.")
        return True

    except Exception as err:  # pylint: disable=broad-except
        print(f"FAIL: Demo creation error: {err}")
        return False


def main():
    """Main test function."""
    print("Running diagnostic suite for the Webly Supervised Fine-Grained Image Recognition project")
    print("=" * 70)

    tests = [
        ("Imports", test_imports),
        ("Data Loader", test_data_loader),
        ("Model Creation", test_model_creation),
        ("Training Components", test_training_components),
        ("Evaluation", test_evaluation),
        ("Demo Creation", test_demo_creation),
    ]

    passed = 0
    total = len(tests)

    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
                print(f"PASS: {test_name} test passed.")
            else:
                print(f"FAIL: {test_name} test failed.")
        except Exception as err:  # pylint: disable=broad-except
            print(f"FAIL: {test_name} test raised unexpected exception: {err}")

    print("\n" + "=" * 70)
    print(f"Summary: {passed}/{total} tests passed.")

    if passed == total:
        print("All diagnostics passed. You can proceed with demos or training runs.")
        print("\nNext steps:")
        print("1. Run the Streamlit demo: python3 run_demo.py --demo streamlit")
        print("2. Run the Gradio demo: python3 run_demo.py --demo gradio")
        print("3. Train a model: python3 train.py --epochs 10")
        print("4. Explore analysis: python3 run_demo.py --demo analysis")
    else:
        print("One or more tests failed. Review the logs above for guidance.")

    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

