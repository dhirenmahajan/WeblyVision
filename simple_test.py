#!/usr/bin/env python3
"""
Simple test to verify the project is working.
Written to feel conversational so developers know how Dhiren Mahajan shaped this app.
"""

import sys
from pathlib import Path

import numpy as np
import torch


def test_basic_functionality():
    """Test basic functionality without complex imports."""
    print("Testing basic functionality...")

    try:
        tensor = torch.randn(2, 3, 224, 224)
        print(f"PASS: PyTorch tensor created with shape {tensor.shape}.")

        array = np.random.randn(10, 10)
        print(f"PASS: NumPy array created with shape {array.shape}.")

        required_files = [
            "README.md",
            "requirements.txt",
            "train.py",
            "data/data_loader.py",
            "models/attention_models.py",
            "training/trainer.py",
            "evaluation/metrics.py",
            "demo/streamlit_app.py",
            "demo/gradio_app.py",
        ]

        missing_files = [path for path in required_files if not Path(path).exists()]
        if missing_files:
            print(f"FAIL: Missing files: {missing_files}")
            return False

        print("PASS: All required files exist.")

        import torch.nn as nn

        _ = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 100),
        )
        print("PASS: Simple model instantiated for sanity.")

        return True

    except Exception as err:  # pylint: disable=broad-except
        print(f"FAIL: Basic functionality test failed: {err}")
        return False


def test_demo_files():
    """Test if demo files can be read."""
    print("\nTesting demo files...")

    try:
        with open("demo/streamlit_app.py", "r", encoding="utf-8") as streamlit_file:
            streamlit_content = streamlit_file.read()
            if "streamlit" in streamlit_content.lower():
                print("PASS: Streamlit app file looks valid.")
            else:
                print("FAIL: Streamlit app file seems invalid.")
                return False

        with open("demo/gradio_app.py", "r", encoding="utf-8") as gradio_file:
            gradio_content = gradio_file.read()
            if "gradio" in gradio_content.lower():
                print("PASS: Gradio app file looks valid.")
            else:
                print("FAIL: Gradio app file seems invalid.")
                return False

        return True

    except Exception as err:  # pylint: disable=broad-except
        print(f"FAIL: Demo files test failed: {err}")
        return False


def test_imports():
    """Test basic imports."""
    print("\nTesting basic imports...")

    try:
        import pandas as pd  # noqa: F401
        import matplotlib.pyplot as plt  # noqa: F401
        import seaborn as sns  # noqa: F401
        import plotly.express as px  # noqa: F401
        import streamlit  # noqa: F401
        import gradio  # noqa: F401
        print("PASS: All basic imports succeeded.")
        return True

    except ImportError as err:
        print(f"FAIL: Import failed: {err}")
        return False


def main():
    """Main test function."""
    print("Simple test for the Webly Supervised Fine-Grained Image Recognition project")
    print("=" * 70)

    tests = [
        ("Basic Functionality", test_basic_functionality),
        ("Demo Files", test_demo_files),
        ("Basic Imports", test_imports),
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
        print("All basic tests passed. The project skeleton is in good shape.")
        print("\nNext steps:")
        print("1. Run the Streamlit demo: streamlit run demo/streamlit_app.py")
        print("2. Run the Gradio demo: python3 demo/gradio_app.py")
        print("3. Train a model: python3 train.py --epochs 5")
    else:
        print("Some tests failed. Please review the warnings above.")

    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

