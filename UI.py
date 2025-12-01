# anemia_ui.py
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load your trained CNN model
model = load_model('AnemiaDUCNN.keras, compile=False')  # Make sure this .h5 file is in the same folder

# Function to select image
def select_image():
    global img_path, img_display
    img_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.png *.jpeg")])
    if img_path:
        img = Image.open(img_path)
        img = img.resize((250, 250))
        img_display = ImageTk.PhotoImage(img)
        image_label.config(image=img_display)
        result_label.config(text="")  # Clear previous result

# Function to detect anemia from selected image
def detect_image():
    if not img_path:
        messagebox.showwarning("Warning", "Please select an image first!")
        return
    img = image.load_img(img_path, target_size=(128, 128))  # Match your CNN input size
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0  # Normalize
    prediction = model.predict(img_array)
    
    # Assuming binary classification (0: No anemia, 1: Anemia)
    if prediction[0][0] > 0.5:
        result = "Anemia Detected"
    else:
        result = "No Anemia Detected"
    result_label.config(text=result)

# Function to delete selected image
def delete_image():
    global img_path, img_display
    img_path = None
    img_display = None
    image_label.config(image='')
    result_label.config(text="")

# Initialize main window
root = tk.Tk()
root.title("Anemia Detection System")
root.geometry("400x550")

# Header
header = tk.Label(root, text="Anemia Detection System", font=("Arial", 20, "bold"))
header.pack(pady=10)

# Body - Buttons
body_frame = tk.Frame(root)
body_frame.pack(pady=10)

img_path = None
img_display = None

btn_select = tk.Button(body_frame, text="Select Image", command=select_image, width=15)
btn_select.grid(row=0, column=0, padx=5)

btn_detect = tk.Button(body_frame, text="Detect Image", command=detect_image, width=15)
btn_detect.grid(row=0, column=1, padx=5)

btn_delete = tk.Button(body_frame, text="Delete Image", command=delete_image, width=15)
btn_delete.grid(row=0, column=2, padx=5)

# Image display
image_label = tk.Label(root)
image_label.pack(pady=10)

# Result display
result_label = tk.Label(root, text="", font=("Arial", 16))
result_label.pack(pady=10)

# Footer
footer = tk.Label(root, text="Created by Kusum Sah", font=("Arial", 12, "italic"))
footer.pack(side="bottom", pady=10)

# Run the application
root.mainloop()
