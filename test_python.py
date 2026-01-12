import sys
print("Python version:", sys.version)
print("Python executable:", sys.executable)

try:
    import tensorflow as tf
    print("TensorFlow version:", tf.__version__)
except ImportError as e:
    print("TensorFlow not installed:", e)

try:
    import numpy as np
    print("NumPy version:", np.__version__)
except ImportError as e:
    print("NumPy not installed:", e)

try:
    from PIL import Image
    print("Pillow installed: Yes")
except ImportError as e:
    print("Pillow not installed:", e)

try:
    import tkinter as tk
    print("Tkinter installed: Yes")
except ImportError as e:
    print("Tkinter not installed:", e)

input("Press Enter to exit...")
