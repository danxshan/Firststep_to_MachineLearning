import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import os

# ---------------- CONFIG ----------------
MODEL_FILENAME = "best_model.h5"
IMG_SIZE = (224, 224)
CLASS_NAMES = ['capacitor','chip','led','resistor','transistor']

# --------------- LOAD MODEL -------------
if not os.path.exists(MODEL_FILENAME):
    raise FileNotFoundError("Model file not found: best_model.h5")

model = tf.keras.models.load_model(MODEL_FILENAME)


def predict_image(img_path):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    x = image.img_to_array(img) / 255.0
    x = np.expand_dims(x, axis=0)
    preds = model.predict(x)[0]
    idx = int(np.argmax(preds))
    return CLASS_NAMES[idx], float(preds[idx])


# ----------------- MODERN UI HELPERS ------------------
def rounded_button(parent, text, command, bg1, bg2):
    btn_canvas = tk.Canvas(parent, width=240, height=45, bd=0,
                           highlightthickness=0, bg="#F1F3F4")
    btn_canvas.pack(pady=8)

    gradient = Image.new("RGB", (240, 45))
    draw = ImageDraw.Draw(gradient)

    for i in range(45):
        r = int(bg1[0] + (bg2[0] - bg1[0]) * i / 45)
        g = int(bg1[1] + (bg2[1] - bg1[1]) * i / 45)
        b = int(bg1[2] + (bg2[2] - bg1[2]) * i / 45)
        draw.line([(0, i), (240, i)], fill=(r, g, b))

    tk_img = ImageTk.PhotoImage(gradient)
    btn_canvas.image = tk_img
    btn_canvas.create_image(0, 0, anchor="nw", image=tk_img)
    btn_canvas.create_text(120, 22, text=text, fill="white",
                           font=("Segoe UI", 12, "bold"))

    btn_canvas.bind("<Button-1>", lambda e: command())


def gradient_header(parent):
    width, height = 500, 80
    banner = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(banner)

    start_color = (90, 30, 180)
    end_color = (150, 60, 255)

    for i in range(height):
        r = int(start_color[0] + (end_color[0]-start_color[0])*i/height)
        g = int(start_color[1] + (end_color[1]-start_color[1])*i/height)
        b = int(start_color[2] + (end_color[2]-start_color[2])*i/height)
        draw.line([(0, i), (width, i)], fill=(r, g, b))

    tk_banner = ImageTk.PhotoImage(banner)
    label = tk.Label(parent, image=tk_banner)
    label.image = tk_banner
    label.place(x=0, y=0)

    # FIXED → removed invalid color "#00000000"
    tk.Label(parent, text="Electronic Component Recognizer",
             font=("Segoe UI", 20, "bold"),
             bg="#5A1EF5",      # SOLID color, no transparency
             fg="white").place(x=50, y=25)


# ---------------- GUI LOGIC ------------------
def upload_image():
    path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")]
    )
    if path:
        show_image_and_predict(path)

def show_image_and_predict(path):
    try:
        img = Image.open(path).convert("RGB")
        img.thumbnail((330, 330))
        tk_img = ImageTk.PhotoImage(img)
        image_label.config(image=tk_img)
        image_label.image = tk_img

        label, conf = predict_image(path)
        prediction_var.set(label.upper())
        confidence_var.set(f"{conf*100:.2f}% Confidence")

    except Exception as e:
        messagebox.showerror("Error", str(e))


# ---------------- MAIN WINDOW ----------------
root = tk.Tk()
root.title("Electronic Component Recognizer")
root.geometry("500x720")
root.resizable(False, False)
root.config(bg="#F1F3F4")

gradient_header(root)

shadow = tk.Frame(root, bg="#D0D0D0")
shadow.place(x=30, y=110, width=440, height=420)

main_card = tk.Frame(root, bg="white")
main_card.place(x=25, y=105, width=440, height=420)

image_label = tk.Label(main_card, bg="white")
image_label.pack(pady=25)

prediction_var = tk.StringVar(value="-")
confidence_var = tk.StringVar(value="-")

tk.Label(main_card, text="Prediction:",
         font=("Segoe UI", 14, "bold"), bg="white").pack()
tk.Label(main_card, textvariable=prediction_var,
         font=("Segoe UI", 18, "bold"), fg="#5A1EF5", bg="white").pack()
tk.Label(main_card, textvariable=confidence_var,
         font=("Segoe UI", 12), fg="gray", bg="white").pack()

button_frame = tk.Frame(root, bg="#F1F3F4")
button_frame.place(x=0, y=560, width=500)

rounded_button(button_frame, "Upload Image", upload_image,
               bg1=(70, 140, 250), bg2=(30, 90, 220))

rounded_button(button_frame, "Quit",
               lambda: root.destroy(),
               bg1=(255, 80, 80), bg2=(230, 30, 50))

root.mainloop()
