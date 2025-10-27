#!/usr/bin/env python3
"""
Demo Runner for Webly Supervised Fine-Grained Image Recognition
Provides easy access to different demo interfaces
"""

import argparse
import subprocess
import sys
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_streamlit_demo():
    """Run Streamlit demo"""
    logger.info("Starting Streamlit demo...")
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            "demo/streamlit_app.py",
            "--server.port", "8500",
            "--server.address", "0.0.0.0"
        ], check=True)
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to start Streamlit demo: {e}")
        sys.exit(1)


def run_gradio_demo():
    """Run Gradio demo"""
    logger.info("Starting Gradio demo...")
    try:
        subprocess.run([
            sys.executable, "demo/gradio_app.py"
        ], check=True)
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to start Gradio demo: {e}")
        sys.exit(1)


def run_training():
    """Run model training"""
    logger.info("Starting model training...")
    try:
        subprocess.run([
            sys.executable, "train.py",
            "--model_type", "efficientnet_attention",
            "--dataset", "webinat",
            "--epochs", "10",
            "--batch_size", "16"
        ], check=True)
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to start training: {e}")
        sys.exit(1)


def run_analysis():
    """Run analysis notebook"""
    logger.info("Starting analysis notebook...")
    try:
        subprocess.run([
            sys.executable, "-m", "jupyter", "notebook",
            "notebooks/analysis.ipynb"
        ], check=True)
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to start analysis notebook: {e}")
        sys.exit(1)


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Run Webly Supervised Fine-Grained Image Recognition Demo"
    )
    
    parser.add_argument(
        '--demo',
        type=str,
        choices=['streamlit', 'gradio', 'training', 'analysis'],
        default='streamlit',
        help='Type of demo to run'
    )
    
    args = parser.parse_args()
    
    # Check if required files exist
    if args.demo == 'streamlit':
        if not Path("demo/streamlit_app.py").exists():
            logger.error("Streamlit app not found. Please check the file path.")
            sys.exit(1)
        run_streamlit_demo()
    
    elif args.demo == 'gradio':
        if not Path("demo/gradio_app.py").exists():
            logger.error("Gradio app not found. Please check the file path.")
            sys.exit(1)
        run_gradio_demo()
    
    elif args.demo == 'training':
        if not Path("train.py").exists():
            logger.error("Training script not found. Please check the file path.")
            sys.exit(1)
        run_training()
    
    elif args.demo == 'analysis':
        if not Path("notebooks/analysis.ipynb").exists():
            logger.error("Analysis notebook not found. Please check the file path.")
            sys.exit(1)
        run_analysis()


if __name__ == "__main__":
    main()

