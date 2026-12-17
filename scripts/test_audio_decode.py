#!/usr/bin/env python3
"""Test script to understand AudioDecoder format"""

from datasets import load_dataset
import numpy as np
import gc

print('Loading IndicVoices Hindi dataset (streaming)...')
ds = load_dataset('ai4bharat/IndicVoices', 'hindi', split='train', streaming=True)

# Get first sample
sample = next(iter(ds))
print(f'\nSample keys: {list(sample.keys())}')

# Check audio
audio = sample.get('audio_filepath')
print(f'\nAudio object type: {type(audio)}')
print(f'Audio object dir: {[x for x in dir(audio) if not x.startswith("_")]}')

# Try get_all_samples
if hasattr(audio, 'get_all_samples'):
    print('\nUsing get_all_samples()...')
    try:
        samples_data = audio.get_all_samples()
        print(f'Samples data type: {type(samples_data)}')
        print(f'Samples data dir: {[x for x in dir(samples_data) if not x.startswith("_")]}')
        
        # Check if it's a tensor
        if hasattr(samples_data, 'numpy'):
            arr = samples_data.numpy()
            print(f'Numpy array shape: {arr.shape}')
            print(f'Numpy array dtype: {arr.dtype}')
    except Exception as e:
        print(f'get_all_samples error: {e}')

# Check metadata
if hasattr(audio, 'metadata'):
    print(f'\nAudio metadata: {audio.metadata}')

# Check text fields
print(f'\n--- Text fields ---')
print(f'text: {sample.get("text", "N/A")}')
print(f'normalized: {sample.get("normalized", "N/A")}')
print(f'verbatim: {sample.get("verbatim", "N/A")}')

# Check metadata
print(f'\n--- Metadata ---')
print(f'duration: {sample.get("duration")}')
print(f'scenario: {sample.get("scenario")}')

# Clean up
del sample
del audio
gc.collect()

print('\nDone!')
