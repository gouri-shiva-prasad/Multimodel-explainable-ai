import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

model_path = os.path.join('ecg', 'ecg_model.h5')
print(f"Loading model from {model_path}...")
model = load_model(model_path)
model.summary()

# Get an image
img_dir = "ecg/MAIN_ECG_DATA/ECG Images of Myocardial Infarction Patients (240x12=2880)"
img_path = os.path.join(img_dir, os.listdir(img_dir)[0])
print(f"Testing with image: {img_path}")

img = cv2.imread(img_path)
img = cv2.resize(img, (128, 128))
img_tensor = img / 255.0
img_tensor = np.expand_dims(img_tensor, axis=0)
img_tensor = tf.cast(img_tensor, tf.float32)

def find_target_layer(model):
    for layer in reversed(model.layers):
        if len(layer.output_shape) == 4 and 'conv' in layer.name.lower():
            return layer.name
    return None

layer_name = find_target_layer(model)
print(f"Target Layer: {layer_name}")

print("\n--- ATTEMPT 1: Standard Keras Graph ---")
try:
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        c, p = grad_model(img_tensor)
        loss = p[:, tf.argmax(p[0])]
    print("✅ Method 1 Success")
except Exception as e:
    print(f"❌ Method 1 Failed: {e}")

print("\n--- ATTEMPT 2: Single Input Tensor ---")
try:
    grad_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[model.get_layer(layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        c, p = grad_model(img_tensor)
        loss = p[:, tf.argmax(p[0])]
    print("✅ Method 2 Success")
except Exception as e:
    print(f"❌ Method 2 Failed: {e}")
    
print("\n--- ATTEMPT 3: Rebuilding Functional Model ---")
try:
    # Logic: Rebuild the graph from scratch
    # This is the "Nuclear Option" if standard graph manipulation fails
    new_input = tf.keras.Input(shape=(128, 128, 3))
    x = new_input
    for layer in model.layers:
        x = layer(x)
    
    new_model = tf.keras.models.Model(inputs=new_input, outputs=x)
    
    # Now try gradcam on new model
    grad_model = tf.keras.models.Model(
        inputs=new_model.input,
        outputs=[new_model.get_layer(layer_name).output, new_model.output]
    )
    with tf.GradientTape() as tape:
        c, p = grad_model(img_tensor)
        loss = p[:, tf.argmax(p[0])]
    print("✅ Method 3 Success")
except Exception as e:
    print(f"❌ Method 3 Failed: {e}")
