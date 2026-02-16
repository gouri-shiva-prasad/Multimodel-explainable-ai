import tensorflow as tf
from tensorflow.keras import layers, models, applications

def build_efficientnet_ecg(input_shape=(128, 128, 3), num_classes=4):
    """
    Builds an EfficientNetB0 model for ECG classification.
    Transfer Learning: Uses ImageNet weights for better feature extraction.
    """
    # 1. Base Model (EfficientNetB0)
    # include_top=False means we cut off the final classification layer
    base_model = applications.EfficientNetB0(
        include_top=False, 
        weights='imagenet', 
        input_shape=input_shape
    )
    
    # Freeze the base model (optional, but good for small datasets)
    # We unfreeze top layers for fine-tuning
    base_model.trainable = True
    
    inputs = layers.Input(shape=input_shape)
    
    # EfficientNet expects specific preprocessing (0-255 inputs mostly, but we'll use Rescaling)
    # The model usually handles it, but let's be explicit
    # EfficientNetB0 standard expectation: 0-255 inputs. 
    # But our pipeline normalizes 0-1. Let's stick to 0-1 and simple rescaling if needed.
    # Actually EfficientNetB0 included preprocess expects 0-255. 
    # We will adjust in training script.
    
    x = base_model(inputs)
    
    # Rebuild Top
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = models.Model(inputs, outputs, name="EfficientNet_ECG")
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def build_tabular_transformer(input_dim, num_classes=1, d_model=32, num_heads=2, num_layers=2):
    """
    Builds a Transformer-based model for Tabular Data.
    Treats the input features as a sequence or learns interactions via Attention.
    """
    inputs = layers.Input(shape=(input_dim,))
    
    # Project inputs to d_model dim
    x = layers.Dense(d_model, activation='relu')(inputs)
    
    # Reshape to (batch, 1, d_model) to treat as sequence of length 1 (context vector)
    # Or typically Transformers want (batch, num_features, dim). 
    # Since our features are scalars, we can project each feature to a vector.
    # Simplified approach: Feed dense vector into MultiHeadAttention "Self-Attention"
    
    # Reshape for Attention: (Batch, Sequence=1, Dim) - Self Attention on the vector
    # This is effectively "Feature Interaction" via Dense layers + Attention
    
    # Better approach for Tabular: "Feature Tokenizer"
    # We will simply expand dims to use MHA for self-interaction if we treat features as dim.
    # Let's use a simpler ResNet-like architecture with Attention mechanism (AutoInt style).
    
    x = layers.Reshape((1, d_model))(x)
    
    for _ in range(num_layers):
        # Attention
        att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model)(x, x)
        x = layers.Add()([x, att]) # Skip Connection
        x = layers.LayerNormalization()(x)
        
        # Feed Forward
        ffn = layers.Dense(d_model, activation='relu')(x)
        ffn = layers.Dense(d_model)(ffn)
        x = layers.Add()([x, ffn])
        x = layers.LayerNormalization()(x)
        
    x = layers.Flatten()(x)
    x = layers.Dense(32, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    
    outputs = layers.Dense(num_classes, activation='sigmoid')(x)
    
    model = models.Model(inputs, outputs, name="TabularTransformer")
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model
