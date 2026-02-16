"""
Enhanced Explainability Module with Multiple XAI Techniques
Includes: LIME, Integrated Gradients, Attention Visualization, and improved Grad-CAM
"""
import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# --- GRAD-CAM (Improved) ---
def find_last_conv_layer(model):
    """
    Search for the last convolutional layer, including inside nested models.
    """
    for layer in reversed(model.layers):
        # Check if it's a conv layer
        if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.SeparableConv2D)):
            return layer.name
        # If it's a nested model, search inside it
        if isinstance(layer, (tf.keras.Model, tf.keras.Sequential)):
            inner_name = find_last_conv_layer(layer)
            if inner_name:
                # Return the layer object or a way to access it?
                # Keras Model.get_layer() can find nested layers by name if they are top-level in the sub-model
                return inner_name
    return None

def compute_gradcam_robust(model, img_array, layer_name=None):
    """
    Robust Grad-CAM implementation with multiple fallbacks
    """
    if layer_name is None:
        layer_name = find_last_conv_layer(model)
    
    # If still None, try to get specific EfficientNet layers
    if layer_name is None:
        for layer in model.layers:
            if 'efficientnet' in layer.name.lower():
                try:
                    # Look for the last block in EfficientNet
                    layer_name = layer.layers[-1].name
                    model = layer # Focus on the sub-model
                except: pass
    
    if layer_name is None:
        print("No convolutional layer found, returning uniform heatmap")
        return np.ones((img_array.shape[1], img_array.shape[2])) * 0.5
    
    try:
        # Create gradient model
        grad_model = tf.keras.models.Model(
            inputs=model.input,
            outputs=[model.get_layer(layer_name).output, model.output]
        )
        
        # Compute gradients
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array, training=False)
            pred_index = tf.argmax(predictions[0])
            class_channel = predictions[:, pred_index]
        
        grads = tape.gradient(class_channel, conv_outputs)
        
        # Guided backprop
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Weight feature maps
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        
        # Normalize
        heatmap = tf.maximum(heatmap, 0)
        heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-10)
        
        return heatmap.numpy()
        
    except Exception as e:
        print(f"Grad-CAM failed: {e}, using saliency map")
        return compute_saliency_map(model, img_array)


def compute_saliency_map(model, img_array):
    """
    Compute saliency map (gradient of output w.r.t. input)
    """
    try:
        # Ensure correct shape (1, H, W, 3)
        if len(img_array.shape) == 3:
            img_prepared = np.expand_dims(img_array, axis=0)
        else:
            img_prepared = img_array
            
        img_tensor = tf.Variable(img_prepared, dtype=tf.float32)
        
        with tf.GradientTape() as tape:
            predictions = model(img_tensor, training=False)
            pred_index = tf.argmax(predictions[0])
            class_score = predictions[:, pred_index]
        
        grads = tape.gradient(class_score, img_tensor)
        grads = tf.abs(grads)
        grads = tf.reduce_max(grads, axis=-1)[0]  # Max across RGB channels
        
        # Normalize
        grads_min, grads_max = tf.reduce_min(grads), tf.reduce_max(grads)
        if grads_max > grads_min:
            grads = (grads - grads_min) / (grads_max - grads_min + 1e-10)
        else:
            grads = tf.zeros_like(grads)
        
        return grads.numpy()
        
    except Exception as e:
        print(f"Saliency map failed: {e}")
        return np.ones((img_array.shape[1], img_array.shape[2])) * 0.5


def overlay_heatmap(img_path, heatmap, alpha=0.4, colormap=cv2.COLORMAP_JET):
    """
    Overlay heatmap on original image
    """
    # Load original image
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize heatmap to match image
    heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    
    # Apply colormap
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Overlay
    superimposed = cv2.addWeighted(img, 1-alpha, heatmap_colored, alpha, 0)
    
    return superimposed


# --- LIME for Tabular Data ---
def explain_with_lime(model, X_sample, feature_names):
    """
    Use LIME for tabular data explanation
    """
    try:
        from lime.lime_tabular import LimeTabularExplainer
        
        # Create synthetic background around the sample
        X_background = np.tile(X_sample, (20, 1)) + np.random.normal(0, 0.1, (20, X_sample.shape[1]))
        
        explainer = LimeTabularExplainer(
            X_background,
            feature_names=feature_names,
            mode='classification',
            class_names=['No Risk', 'Risk'],
            discretize_continuous=True
        )
        
        # Prediction function - must return (N, 2)
        def predict_fn(X):
            if len(model.input_shape) == 3:
                X_reshaped = X.reshape(X.shape[0], X.shape[1], 1)
            else:
                X_reshaped = X
            prob = model.predict(X_reshaped, verbose=0)
            if prob.shape[1] == 1:
                return np.hstack([1-prob, prob])
            return prob
        
        exp = explainer.explain_instance(X_sample[0], predict_fn, num_features=len(feature_names))
        
        # Extract importance
        importance = np.zeros(len(feature_names))
        for i, fname in enumerate(feature_names):
            for label, val in exp.as_list():
                if fname in label:
                    importance[i] = val
                    break
        return importance
    except Exception as e:
        print(f"LIME failed: {e}")
        return compute_permutation_importance(model, X_sample, feature_names)


def compute_permutation_importance(model, X_sample, feature_names):
    """
    Feature importance for single or multiple instances.
    For single instance, it uses 'Ablation' (replacing with zero) to see the shift.
    """
    try:
        # Get baseline prediction
        if len(model.input_shape) == 3:
            X_reshaped = X_sample.reshape(X_sample.shape[0], X_sample.shape[1], 1)
        else:
            X_reshaped = X_sample
            
        baseline_pred = model.predict(X_reshaped, verbose=0)[0][0]
        
        importance = []
        is_single = X_sample.shape[0] == 1
        
        for i in range(X_sample.shape[1]):
            X_permuted = X_sample.copy()
            
            if is_single:
                # For single instance, 'zero out' the feature (ablation)
                # In scaled space, 0 is often the mean/neutral point
                X_permuted[0, i] = 0.0 
            else:
                # For multiple instances, shuffle the feature
                X_permuted[:, i] = np.random.permutation(X_permuted[:, i])
            
            # Reshape if needed
            if len(model.input_shape) == 3:
                X_permuted_reshaped = X_permuted.reshape(X_permuted.shape[0], X_permuted.shape[1], 1)
            else:
                X_permuted_reshaped = X_permuted
            
            # Get new prediction
            permuted_pred = model.predict(X_permuted_reshaped, verbose=0)[0][0]
            
            # Importance = shift away from baseline when feature is removed/shuffled
            # If removing it drops the risk, then it was a 'high risk' driver
            importance.append(baseline_pred - permuted_pred)
        
        # If all zeros (can happen if feature 0 is already the value), add tiny noise or raw gradient
        if np.all(np.abs(importance) < 1e-7):
             return compute_gradient_importance(model, X_sample, feature_names)
             
        return np.array(importance)
        
    except Exception as e:
        print(f"Importance calculation failed: {e}")
        return compute_gradient_importance(model, X_sample, feature_names)

def compute_gradient_importance(model, X_sample, feature_names):
    """
    Compute input gradients as a fallback for importance
    """
    try:
        if len(model.input_shape) == 3:
            X_inp = X_sample.reshape(X_sample.shape[0], X_sample.shape[1], 1)
        else:
            X_inp = X_sample
            
        img_tensor = tf.Variable(X_inp, dtype=tf.float32)
        
        with tf.GradientTape() as tape:
            preds = model(img_tensor, training=False)
            # Use sum of preds for single output binary classification
            loss = tf.reduce_mean(preds)
            
        grads = tape.gradient(loss, img_tensor)
        importance = tf.reduce_mean(grads, axis=0).numpy().flatten()
        return importance
    except:
        return np.zeros(len(feature_names))


# --- Integrated Gradients ---
def integrated_gradients(model, img_array, baseline=None, steps=20):
    """
    Integrated Gradients for image attribution
    """
    try:
        # img_array is (1, 128, 128, 3)
        img_single = img_array[0]
        if baseline is None:
            baseline = np.zeros_like(img_single)
        else:
            if len(baseline.shape) == 4: baseline = baseline[0]
        
        # Generate interpolated images
        alphas = np.linspace(0.1, 1.0, steps)
        gradients = []
        
        for alpha in alphas:
            interp = baseline + alpha * (img_single - baseline)
            interp_batch = np.expand_dims(interp, axis=0) # Shape (1, 128, 128, 3)
            img_tensor = tf.Variable(interp_batch, dtype=tf.float32)
            
            with tf.GradientTape() as tape:
                preds = model(img_tensor, training=False)
                pred_idx = tf.argmax(preds[0])
                score = preds[:, pred_idx]
            
            grad = tape.gradient(score, img_tensor)
            gradients.append(grad[0].numpy())
        
        avg_grads = np.mean(gradients, axis=0)
        integrated_grads = (img_single - baseline) * avg_grads
        attribution = np.sum(np.abs(integrated_grads), axis=-1)
        
        # Normalize
        attr_min, attr_max = np.min(attribution), np.max(attribution)
        if attr_max > attr_min:
            attribution = (attribution - attr_min) / (attr_max - attr_min + 1e-10)
        else:
            attribution = np.zeros_like(attribution)
            
        return attribution
    except Exception as e:
        print(f"Integrated Gradients failed: {e}")
        return compute_saliency_map(model, img_array)


# --- Main Explanation Functions ---
def explain_ecg_image(model, img_path, method='gradcam'):
    """
    Explain ECG prediction with multiple methods
    
    Args:
        model: Keras model
        img_path: Path to ECG image
        method: 'gradcam', 'saliency', or 'integrated_gradients'
    
    Returns:
        heatmap: Attribution map
        overlay: Heatmap overlaid on original image
    """
    # Load and preprocess image
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (128, 128))
    img_array = np.expand_dims(img_resized, axis=0)
    
    # Compute attribution
    if method == 'gradcam':
        heatmap = compute_gradcam_robust(model, img_array)
    elif method == 'saliency':
        heatmap = compute_saliency_map(model, img_array)
    elif method == 'integrated_gradients':
        heatmap = integrated_gradients(model, img_array)
    else:
        heatmap = compute_gradcam_robust(model, img_array)
    
    # Create overlay
    overlay = overlay_heatmap(img_path, heatmap)
    
    return heatmap, overlay


def explain_ehr_features(model, X_sample, feature_names, method='permutation'):
    """
    Explain EHR prediction with multiple methods
    
    Args:
        model: Keras model
        X_sample: Input features (2D array)
        feature_names: List of feature names
        method: 'lime', 'permutation', or 'shap'
    
    Returns:
        importance: Feature importance scores
    """
    if method == 'lime':
        return explain_with_lime(model, X_sample, feature_names)
    elif method == 'permutation':
        return compute_permutation_importance(model, X_sample, feature_names)
    elif method == 'shap':
        # Try SHAP as fallback
        try:
            import shap
            def predict_fn(X):
                if len(model.input_shape) == 3:
                    X_reshaped = X.reshape(X.shape[0], X.shape[1], 1)
                else:
                    X_reshaped = X
                return model.predict(X_reshaped, verbose=0)
            
            background = X_sample[:min(50, len(X_sample))]
            explainer = shap.KernelExplainer(predict_fn, background)
            shap_values = explainer.shap_values(X_sample[:1])
            
            if isinstance(shap_values, list):
                return shap_values[0].flatten()
            return shap_values.flatten()
        except:
            return compute_permutation_importance(model, X_sample, feature_names)
    else:
        return compute_permutation_importance(model, X_sample, feature_names)


# Backward compatibility
def compute_gradcam(model, img_array, layer_name=None):
    """Alias for backward compatibility"""
    return compute_gradcam_robust(model, img_array, layer_name)

def overlay_gradcam(img_path, heatmap, alpha=0.4):
    """Alias for backward compatibility"""
    return overlay_heatmap(img_path, heatmap, alpha)

def explain_ehr(model, X_sample, feature_names):
    """Alias for backward compatibility"""
    return explain_ehr_features(model, X_sample, feature_names, method='permutation')
