#!/usr/bin/env python3
"""
Easy demo starter for Webly Supervised Fine-Grained Image Recognition
"""

import subprocess
import sys
def start_streamlit():
    """Start Streamlit demo."""
    print("Starting Streamlit demo...")
    print("The demo will open in your browser at: http://localhost:8501")
    print("Press Ctrl+C to stop the demo")
    print("-" * 50)
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            "demo/streamlit_app.py",
            "--server.port", "8501",
            "--server.address", "0.0.0.0"
        ])
    except KeyboardInterrupt:
        print("\nStreamlit demo stopped cleanly.")
    except Exception as e:
        print(f"Error starting Streamlit: {e}")

def start_gradio():
    """Start Gradio demo."""
    print("Starting Gradio demo...")
    print("The demo will open in your browser at: http://localhost:7860")
    print("Press Ctrl+C to stop the demo")
    print("-" * 50)
    
    try:
        subprocess.run([sys.executable, "demo/gradio_app.py"])
    except KeyboardInterrupt:
        print("\nGradio demo stopped cleanly.")
    except Exception as e:
        print(f"Error starting Gradio: {e}")

def show_project_info():
    """Show project information."""
    print("Webly Supervised Fine-Grained Image Recognition Project")
    print("=" * 60)
    print("Key features:")
    print("  - Attention mechanisms (CBAM, SE-Block, Fine-Grained)")
    print("  - Noise-robust training with curriculum learning")
    print("  - EfficientNet, ViT, and hybrid model options")
    print("  - Interactive demos with real-time inference")
    print("  - Comprehensive evaluation and visualization")
    print()
    print("Datasets:")
    print("  - WebiNat-5089: more than one million images across 5,089 categories")
    print("  - WebFG-496: about 53k images covering bird, aircraft, and car categories")
    print()
    print("Quick start tips:")
    print("  1. Streamlit Demo: python3 start_demo.py streamlit")
    print("  2. Gradio Demo: python3 start_demo.py gradio")
    print("  3. Train Model: python3 train.py --epochs 5")
    print()

def main():
    """Main function"""
    if len(sys.argv) < 2:
        show_project_info()
        print("Usage:")
        print("  python3 start_demo.py streamlit  # Start Streamlit demo")
        print("  python3 start_demo.py gradio    # Start Gradio demo")
        print("  python3 start_demo.py info       # Show project info")
        return
    
    demo_type = sys.argv[1].lower()
    
    if demo_type == "streamlit":
        start_streamlit()
    elif demo_type == "gradio":
        start_gradio()
    elif demo_type == "info":
        show_project_info()
    else:
        print(f"Unknown demo type: {demo_type}")
        print("Available options: streamlit, gradio, info")

if __name__ == "__main__":
    main()

