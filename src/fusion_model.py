import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

def build_cross_modal_attention_fusion(ehr_feature_dim=32, ecg_feature_dim=1280, num_classes=1):
    """
    Cross-Modal Attention Fusion Network.
    Allows EHR and ECG features to attend to each other before final prediction.
    
    Args:
        ehr_feature_dim: Dimension of EHR feature vector
        ecg_feature_dim: Dimension of ECG feature vector (from EfficientNet GAP)
        num_classes: Output classes (1 for binary risk)
    """
    # Inputs
    ehr_input = layers.Input(shape=(ehr_feature_dim,), name='ehr_features')
    ecg_input = layers.Input(shape=(ecg_feature_dim,), name='ecg_features')
    
    # Project to common dimension
    common_dim = 128
    ehr_proj = layers.Dense(common_dim, activation='relu', name='ehr_projection')(ehr_input)
    ecg_proj = layers.Dense(common_dim, activation='relu', name='ecg_projection')(ecg_input)
    
    # Reshape for attention (batch, 1, dim)
    ehr_seq = layers.Reshape((1, common_dim))(ehr_proj)
    ecg_seq = layers.Reshape((1, common_dim))(ecg_proj)
    
    # Concatenate to form sequence (batch, 2, dim)
    combined_seq = layers.Concatenate(axis=1)([ehr_seq, ecg_seq])
    
    # Self-Attention across modalities
    attention_output = layers.MultiHeadAttention(
        num_heads=4, 
        key_dim=common_dim,
        name='cross_modal_attention'
    )(combined_seq, combined_seq)
    
    # Add & Norm
    attention_output = layers.Add()([combined_seq, attention_output])
    attention_output = layers.LayerNormalization()(attention_output)
    
    # Feed Forward
    ffn = layers.Dense(common_dim, activation='relu')(attention_output)
    ffn = layers.Dense(common_dim)(ffn)
    ffn_output = layers.Add()([attention_output, ffn])
    ffn_output = layers.LayerNormalization()(ffn_output)
    
    # Global pooling and classification
    pooled = layers.GlobalAveragePooling1D()(ffn_output)
    
    x = layers.Dense(64, activation='relu')(pooled)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation='relu')(x)
    
    output = layers.Dense(num_classes, activation='sigmoid', name='risk_output')(x)
    
    model = models.Model(inputs=[ehr_input, ecg_input], outputs=output, name='CrossModalFusion')
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model
