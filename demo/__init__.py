"""
Demo package for Webly Supervised Fine-Grained Image Recognition
"""

from .streamlit_app import *
from .gradio_app import create_gradio_app

__all__ = [
    'create_gradio_app'
]

