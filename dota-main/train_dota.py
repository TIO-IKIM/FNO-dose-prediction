#!/usr/bin/env python
# coding: utf-8

# Transformer Dose Calculation 
## Import libraries and define auxiliary functions
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import h5py
import json
import random
import sys
sys.path.append('./src')
import numpy as np
import tensorflow as tf
from generators import DataGenerator
from models import dota_energies
from preprocessing import DataRescaler
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
from tensorflow.config import list_physical_devices

print(list_physical_devices('GPU'))

## Define hyperparameters
batch_size = 8
num_epochs = 56
learning_rate = 0.0001
weight_decay = 0.0001

# Load model and data hyperparameters
with open('./hyperparam.json', 'r') as hfile:
    param = json.load(hfile)

# Load data files
path = 'converted_data/'
path_pretrained = './weights/original/weights.ckpt'
path_ckpt = './weights/finetuned_all_data_80/weights.ckpt'
os.makedirs(os.path.dirname(path_ckpt), exist_ok=True)
filename = path + "all_data_train.h5" 

train_split = 0.90
with h5py.File(filename, 'r') as fh:
    listIDs = [*range(fh['geometry'].shape[-1])]

# Training, validation split
random.seed(333)
random.shuffle(listIDs)
trainIDs = listIDs[:int(round(train_split * len(listIDs)))]
valIDs = listIDs[int(round(train_split * len(listIDs))):]

print('Number of training samples: ', len(trainIDs))
print('Number of validation samples: ', len(valIDs))

# Calculate or load normalization constants
scaler = DataRescaler(path, filename=filename)
scaler.load(inputs=True, outputs=True)
scale = {
    'y_min': scaler.y_min, 'y_max': scaler.y_max,
    'x_min': scaler.x_min, 'x_max': scaler.x_max,
    'e_min': 70, 'e_max': 220
}

# Initialize generators
train_gen = DataGenerator(trainIDs, batch_size, filename, scale, num_energies=1)
val_gen = DataGenerator(valIDs, batch_size, filename, scale, num_energies=1)

print(param, "all hyperparameters loaded successfully.")

# 1. Define the main training model
transformer = dota_energies(
    num_tokens=param['num_tokens'],
    input_shape=param['data_shape'],
    projection_dim=param['projection_dim'],
    num_heads=param['num_heads'],
    num_transformers=param['num_transformers'], 
    kernel_size=param['kernel_size'],
    causal=True
)

# 2. Build a temporary model solely to extract the raw layer weights
temp_model = dota_energies(
    num_tokens=param['num_tokens'],
    input_shape=param['data_shape'],
    projection_dim=param['projection_dim'],
    num_heads=param['num_heads'],
    num_transformers=param['num_transformers'], 
    kernel_size=param['kernel_size'],
    causal=True
)
temp_model.load_weights(path_pretrained).expect_partial()

# 3. Transfer ONLY the pure NumPy weights into your training model (strips old optimizer state)
transformer.set_weights(temp_model.get_weights())
del temp_model

transformer.summary()

total_params = transformer.count_params()
trainable_params = sum([np.prod(w.shape) for w in transformer.trainable_weights])
non_trainable_params = sum([np.prod(w.shape) for w in transformer.non_trainable_weights])
print(f"Total parameters: {total_params:,} | Trainable: {trainable_params:,} | Non-trainable: {non_trainable_params:,}")

# 4. Compile with a fresh AdamW optimizer
random.seed()
optimizer = AdamW(learning_rate=learning_rate, weight_decay=weight_decay)
transformer.compile(optimizer=optimizer, loss='mse', metrics=[])

# Callbacks
checkpoint = ModelCheckpoint(
    filepath=path_ckpt,
    save_weights_only=True,
    save_best_only=True,
    monitor='val_loss',
    mode='min',
    verbose=1
)

lr_scheduler = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=1e-6,
    verbose=1
)

early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=15,
    restore_best_weights=True,
    verbose=1
)

history = transformer.fit(
    x=train_gen,
    validation_data=val_gen,
    epochs=num_epochs,
    verbose=1,
    callbacks=[checkpoint, lr_scheduler, early_stopping],
    workers=4,
    use_multiprocessing=False,
    max_queue_size=10
)