import numpy as np
import cv2
from cv2 import dnn
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk

#model files
PROTO_FILE = 'model/colorization_deploy_v2.prototxt'
MODEL_FILE = 'model/colorization_release_v2.caffemodel'
HULL_PTS = 'model/pts_in_hull.npy'

# Load model
net = dnn.readNetFromCaffe(PROTO_FILE, MODEL_FILE)
kernel = np.load(HULL_PTS)

class8 = net.getLayerId("class8_ab")
conv8 = net.getLayerId("conv8_313_rh")
pts = kernel.transpose().reshape(2, 313, 1, 1)
net.getLayer(class8).blobs = [pts.astype("float32")]
net.getLayer(conv8).blobs = [np.full([1, 313], 2.606, dtype="float32")]

current_colorized_image = None

# colorise Function
def colorize_image(image_path):
    img = cv2.imread(image_path)
    scaled = img.astype("float32") / 255.0
    lab_img = cv2.cvtColor(scaled, cv2.COLOR_BGR2LAB)

    resized = cv2.resize(lab_img, (224, 224))
    L = cv2.split(resized)[0]
    L -= 50

    net.setInput(cv2.dnn.blobFromImage(L))
    ab_channel = net.forward()[0, :, :, :].transpose((1, 2, 0))
    ab_channel = cv2.resize(ab_channel, (img.shape[1], img.shape[0]))

    L = cv2.split(lab_img)[0]
    colorized = np.concatenate((L[:, :, np.newaxis], ab_channel), axis=2)
    colorized = cv2.cvtColor(colorized, cv2.COLOR_LAB2BGR)
    colorized = np.clip(colorized, 0, 1)
    colorized = (255 * colorized).astype("uint8")

    return img, colorized

# Function to open a file
def open_file():
    global current_colorized_image
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.png;*.jpg;*.jpeg")])
    if file_path:
        original, colorized = colorize_image(file_path)
        current_colorized_image = colorized  # Save the colorized image globally

        # Convert images to RGB for display
        original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        colorized = cv2.cvtColor(colorized, cv2.COLOR_BGR2RGB)

        # Resize images for display
        display_size = (600, 600)
        original = cv2.resize(original, display_size)
        colorized = cv2.resize(colorized, display_size)

        original_img = ImageTk.PhotoImage(image=Image.fromarray(original))
        colorized_img = ImageTk.PhotoImage(image=Image.fromarray(colorized))

        # Update the GUI with the images
        original_label.config(image=original_img, text="")
        original_label.image = original_img
        colorized_label.config(image=colorized_img, text="")
        colorized_label.image = colorized_img

# Function to save the colorized image
def save_file():
    global current_colorized_image
    if current_colorized_image is not None:
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg"), ("All files", "*.*")]
        )
        if file_path:
            cv2.imwrite(file_path, current_colorized_image)
            print(f"Image saved to {file_path}")

# GUI
root = tk.Tk()
root.title("Grayscale to Colorizer")
root.geometry("1400x700")

# frame
frame = tk.Frame(root)
frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

# Labels
original_label = tk.Label(frame, bg="gray")
original_label.grid(row=0, column=0, padx=10, pady=10)

colorized_label = tk.Label(frame, bg="gray")
colorized_label.grid(row=0, column=1, padx=10, pady=10)

# Buttons
load_button = tk.Button(root, text="Load Grayscale Image", command=open_file, bg="blue", fg="white", font=("Arial", 14))
load_button.pack(pady=10)

save_button = tk.Button(root, text="Save Colorized Image", command=save_file, bg="green", fg="white", font=("Arial", 14))
save_button.pack(pady=10)

# Start GUI loop
root.mainloop()
