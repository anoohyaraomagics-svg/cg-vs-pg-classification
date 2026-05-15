#!/usr/bin/env python3
"""
CG vs PG Classification Training Script
- Uses MobileNetV2 transfer learning
- Supports data augmentation and class balancing
- Generates comprehensive training metrics and visualizations
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import yaml

def load_config():
    """Load configuration from config.yaml"""
    try:
        with open('config/config.yaml', 'r') as f:
            return yaml.safe_load(f)
    except:
        return {
            'image_size': [224, 224],
            'batch_size': 32,
            'epochs': 50,
            'learning_rate': 0.001,
            'validation_split': 0.2
        }

def create_datasets(cg_dir, pg_dir, config):
    """Create training and validation datasets"""
    # Data augmentation
    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        shear_range=0.2,
        fill_mode='nearest',
        validation_split=config['validation_split']
    )
    
    # Training dataset
    train_dataset = train_datagen.flow_from_directory(
        os.path.dirname(cg_dir),
        target_size=config['image_size'],
        batch_size=config['batch_size'],
        class_mode='binary',
        subset='training',
        shuffle=True
    )
    
    # Validation dataset
    val_dataset = train_datagen.flow_from_directory(
        os.path.dirname(cg_dir),
        target_size=config['image_size'],
        batch_size=config['batch_size'],
        class_mode='binary',
        subset='validation',
        shuffle=False
    )
    
    return train_dataset, val_dataset

def create_model(config):
    """Create MobileNetV2 model with custom head"""
    # Load MobileNetV2 with ImageNet weights
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(*config['image_size'], 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze base model
    base_model.trainable = False
    
    # Add custom classification head
    inputs = tf.keras.Input(shape=(*config['image_size'], 3))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(1, activation='sigmoid')(x)
    
    model = tf.keras.Model(inputs, outputs)
    
    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config['learning_rate']),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC()]
    )
    
    return model, base_model

def calculate_class_weights(train_dataset):
    """Calculate class weights for imbalanced datasets"""
    class_counts = np.bincount(train_dataset.classes)
    total = len(train_dataset.classes)
    class_weights = {
        0: total / (2 * class_counts[0]),  # CG
        1: total / (2 * class_counts[1])   # PG
    }
    return class_weights

def train_model(cg_dir, pg_dir):
    """Main training function"""
    config = load_config()
    
    print("Creating datasets...")
    train_dataset, val_dataset = create_datasets(cg_dir, pg_dir, config)
    
    print("Creating model...")
    model, base_model = create_model(config)
    
    print("Calculating class weights...")
    class_weights = calculate_class_weights(train_dataset)
    
    # Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7
        ),
        tf.keras.callbacks.ModelCheckpoint(
            'models/mobilenet_v2_cg_pg_checkpoint.keras',
            monitor='val_accuracy',
            save_best_only=True
        )
    ]
    
    print("Starting initial training...")
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=config['epochs'],
        class_weight=class_weights,
        callbacks=callbacks
    )
    
    # Fine-tuning phase
    print("Starting fine-tuning...")
    base_model.trainable = True
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config['learning_rate']/10),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC()]
    )
    
    fine_tune_history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=config['epochs']//2,
        class_weight=class_weights,
        callbacks=callbacks
    )
    
    # Combine histories
    combined_history = {
        'accuracy': history.history['accuracy'] + fine_tune_history.history['accuracy'],
        'val_accuracy': history.history['val_accuracy'] + fine_tune_history.history['val_accuracy'],
        'loss': history.history['loss'] + fine_tune_history.history['loss'],
        'val_loss': history.history['val_loss'] + fine_tune_history.history['val_loss']
    }
    
    # Save model
    model.save('models/mobilenet_v2_cg_pg_complete.keras')
    
    # Generate predictions for metrics
    print("Generating predictions...")
    y_pred = model.predict(val_dataset, verbose=0)
    y_pred_classes = (y_pred > 0.5).astype(int)
    y_true = val_dataset.classes
    
    # Calculate metrics
    report = classification_report(y_true, y_pred_classes, target_names=['CG', 'PG'], output_dict=True)
    cm = confusion_matrix(y_true, y_pred_classes)
    roc_auc = roc_auc_score(y_true, y_pred)
    
    # Save results
    results = {
        'metrics': {
            'accuracy': report['accuracy'],
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'roc_auc': roc_auc
        },
        'training_history': combined_history,
        'config': config
    }
    
    with open('models/complete_training_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Generate visualizations
    generate_plots(combined_history, cm, y_true, y_pred)
    
    print("Training completed successfully!")
    print(f"Final Accuracy: {report['accuracy']:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")
    
    return model, results

def generate_plots(history, cm, y_true, y_pred):
    """Generate training visualizations"""
    os.makedirs('results', exist_ok=True)
    
    # Training history
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history['accuracy'], label='Train Accuracy')
    plt.plot(history['val_accuracy'], label='Val Accuracy')
    plt.title('Training History')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history['loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('results/training_history.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Confusion Matrix
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['CG', 'PG'])
    plt.yticks(tick_marks, ['CG', 'PG'])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                    horizontalalignment="center",
                    color="white" if cm[i, j] > thresh else "black")
    
    plt.tight_layout()
    plt.savefig('results/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc_score(y_true, y_pred):.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig('results/roc_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Precision-Recall Curve
    from sklearn.metrics import precision_recall_curve, average_precision_score
    precision, recall, _ = precision_recall_curve(y_true, y_pred)
    avg_precision = average_precision_score(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (AP = {avg_precision:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.grid(True)
    plt.savefig('results/pr_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save classification report
    report = classification_report(y_true, (y_pred > 0.5).astype(int), target_names=['CG', 'PG'])
    with open('results/classification_report.txt', 'w') as f:
        f.write(report)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train CG vs PG Classifier')
    parser.add_argument('--cg_dir', required=True, help='Path to CG images directory')
    parser.add_argument('--pg_dir', required=True, help='Path to PG images directory')
    
    args = parser.parse_args()
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Train the model
    model, results = train_model(args.cg_dir, args.pg_dir)
