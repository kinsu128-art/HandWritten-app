"""
Handwritten Digit Recognition Program
Uses a CNN trained on MNIST dataset with a Tkinter drawing interface
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageDraw, ImageOps
import os

# Constants
MODEL_PATH = "digit_model.keras"
CANVAS_SIZE = 280
IMAGE_SIZE = 28


def create_model():
    """Create a CNN model for digit recognition"""
    model = keras.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def train_model():
    """Train the model on MNIST dataset"""
    print("Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    # Normalize and reshape data
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)

    # Convert labels to categorical
    y_train = keras.utils.to_categorical(y_train, 10)
    y_test = keras.utils.to_categorical(y_test, 10)

    print("Creating and training model...")
    model = create_model()

    model.fit(
        x_train, y_train,
        batch_size=128,
        epochs=5,
        validation_split=0.1,
        verbose=1
    )

    # Evaluate model
    score = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {score[1]*100:.2f}%")

    # Save model
    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

    return model


def load_or_train_model():
    """Load existing model or train a new one"""
    if os.path.exists(MODEL_PATH):
        print("Loading existing model...")
        return keras.models.load_model(MODEL_PATH)
    else:
        print("No existing model found. Training new model...")
        return train_model()


class DigitRecognitionApp:
    """Main application class for digit recognition"""

    def __init__(self, model):
        self.model = model
        self.root = tk.Tk()
        self.root.title("Handwritten Digit Recognition")
        self.root.resizable(False, False)

        # Create PIL image for drawing
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw = ImageDraw.Draw(self.image)

        self.setup_ui()
        self.last_x = None
        self.last_y = None

    def setup_ui(self):
        """Setup the user interface"""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky="nsew")

        # Instructions
        instructions = ttk.Label(
            main_frame,
            text="Draw a digit (0-9) in the box below",
            font=("Arial", 12)
        )
        instructions.grid(row=0, column=0, columnspan=2, pady=(0, 10))

        # Canvas for drawing
        self.canvas = tk.Canvas(
            main_frame,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg="black",
            cursor="cross"
        )
        self.canvas.grid(row=1, column=0, columnspan=2, pady=10)

        # Bind mouse events
        self.canvas.bind("<Button-1>", self.start_draw)
        self.canvas.bind("<B1-Motion>", self.draw_line)
        self.canvas.bind("<ButtonRelease-1>", self.stop_draw)

        # Buttons frame
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=2, column=0, columnspan=2, pady=10)

        # Recognize button
        recognize_btn = ttk.Button(
            button_frame,
            text="Recognize",
            command=self.recognize_digit
        )
        recognize_btn.pack(side=tk.LEFT, padx=5)

        # Clear button
        clear_btn = ttk.Button(
            button_frame,
            text="Clear",
            command=self.clear_canvas
        )
        clear_btn.pack(side=tk.LEFT, padx=5)

        # Result label
        self.result_var = tk.StringVar(value="Draw a digit and click 'Recognize'")
        result_label = ttk.Label(
            main_frame,
            textvariable=self.result_var,
            font=("Arial", 14, "bold")
        )
        result_label.grid(row=3, column=0, columnspan=2, pady=10)

        # Confidence frame
        self.confidence_frame = ttk.LabelFrame(main_frame, text="Confidence Scores", padding="5")
        self.confidence_frame.grid(row=4, column=0, columnspan=2, pady=10, sticky="ew")

        # Create progress bars for each digit
        self.confidence_bars = []
        self.confidence_labels = []

        for i in range(10):
            row = i // 5
            col = i % 5

            frame = ttk.Frame(self.confidence_frame)
            frame.grid(row=row, column=col, padx=5, pady=2)

            label = ttk.Label(frame, text=f"{i}:", width=3)
            label.pack(side=tk.LEFT)

            bar = ttk.Progressbar(frame, length=60, mode="determinate")
            bar.pack(side=tk.LEFT)

            conf_label = ttk.Label(frame, text="0%", width=5)
            conf_label.pack(side=tk.LEFT)

            self.confidence_bars.append(bar)
            self.confidence_labels.append(conf_label)

    def start_draw(self, event):
        """Start drawing on mouse press"""
        self.last_x = event.x
        self.last_y = event.y

    def draw_line(self, event):
        """Draw line on canvas and PIL image"""
        if self.last_x and self.last_y:
            # Draw on canvas
            self.canvas.create_line(
                self.last_x, self.last_y, event.x, event.y,
                fill="white", width=15, capstyle=tk.ROUND, smooth=True
            )
            # Draw on PIL image
            self.draw.line(
                [self.last_x, self.last_y, event.x, event.y],
                fill=255, width=15
            )

        self.last_x = event.x
        self.last_y = event.y

    def stop_draw(self, event):
        """Stop drawing on mouse release"""
        self.last_x = None
        self.last_y = None

    def clear_canvas(self):
        """Clear the drawing canvas"""
        self.canvas.delete("all")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw = ImageDraw.Draw(self.image)
        self.result_var.set("Draw a digit and click 'Recognize'")

        # Reset confidence bars
        for i in range(10):
            self.confidence_bars[i]["value"] = 0
            self.confidence_labels[i]["text"] = "0%"

    def preprocess_image(self):
        """Preprocess the drawn image for the model"""
        # Resize to 28x28
        img = self.image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)

        # Convert to numpy array and normalize
        img_array = np.array(img).astype("float32") / 255.0

        # Add batch and channel dimensions
        img_array = img_array.reshape(1, IMAGE_SIZE, IMAGE_SIZE, 1)

        return img_array

    def recognize_digit(self):
        """Recognize the drawn digit"""
        # Preprocess the image
        img_array = self.preprocess_image()

        # Make prediction
        predictions = self.model.predict(img_array, verbose=0)[0]
        predicted_digit = np.argmax(predictions)
        confidence = predictions[predicted_digit] * 100

        # Update result
        self.result_var.set(f"Predicted: {predicted_digit} (Confidence: {confidence:.1f}%)")

        # Update confidence bars
        for i in range(10):
            conf = predictions[i] * 100
            self.confidence_bars[i]["value"] = conf
            self.confidence_labels[i]["text"] = f"{conf:.0f}%"

    def run(self):
        """Run the application"""
        self.root.mainloop()


def main():
    """Main function"""
    print("=" * 50)
    print("Handwritten Digit Recognition")
    print("=" * 50)

    # Load or train model
    model = load_or_train_model()

    # Create and run application
    print("\nStarting application...")
    print("Draw a digit in the window and click 'Recognize'")

    app = DigitRecognitionApp(model)
    app.run()


if __name__ == "__main__":
    main()
