import os
import pickle
import requests
import numpy as np


import os
import re
import unicodedata

# File paths
base_dir = os.path.dirname(__file__)
input_path = os.path.join(base_dir, 'data', 'austen-full.txt')
output_path = os.path.join(base_dir, 'data', 'austen.txt')

# Define exclusion patterns
patterns = [
  r'[A-Z]{2,}',               # a) Two consecutive capitals
  r'Jane Austen',             # b) Name
  r'Table',                   # c) "Table"
  r'Note',                    # d) "Note"
  r'^[0-9\s\(\)\*]+$',        # e) Numbers, whitespace, (), *
  r'^\[',                     # f) Starts with [
  r'_First',                  # g) Contains _First
  r'^Chapter'                 # h) Starts with "Chapter"
]

# Compile for speed
combined_regex = re.compile('|'.join(patterns))

with open(input_path, 'r', encoding='utf-8') as f:
  lines = f.readlines()

cleaned_lines = []

for i, line in enumerate(lines):

  if line.strip() == "":
      continue
  
  if combined_regex.search(line):
      continue

  # 2. Normalize to ASCII (removes accents/curly quotes)
  # We decompose Unicode and then encode back to ASCII, ignoring errors
  normalized = unicodedata.normalize('NFKD', line).encode('ascii', 'ignore').decode('ascii')

  # 3. Remove underscores
  final_line = re.sub(r' +_Frontispiece_', '', normalized)
  final_line = final_line.replace("_", "")
  final_line = final_line.replace("  ", " ")


  cleaned_lines.append(final_line)
  cleaned_lines.append("\n")

# Write the output
with open(output_path, 'w', encoding='ascii') as f:
    f.writelines(cleaned_lines)

print(f"Cleaning complete. Created: {output_path}")
print(f"Original lines: {len(lines)} | Cleaned lines: {len(cleaned_lines)}")

# open austen.txt
input_file_path = os.path.join(os.path.dirname(__file__), 'data', 'austen.txt')
with open(input_file_path, 'r') as f:
    data = f.read()
print(f"length of dataset in characters: {len(data):,}")

# get all the unique characters that occur in this text
chars = sorted(list(set(data)))
vocab_size = len(chars)
print("all the unique characters:", ''.join(chars))
print(f"vocab size: {vocab_size:,}")

# create a mapping from characters to integers
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
def encode(s):
    return [stoi[c] for c in s] # encoder: take a string, output a list of integers
def decode(l):
    return ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

# create the train and test splits
n = len(data)
train_data = data[:int(n*0.9)]
val_data = data[int(n*0.9):]

# encode both to integers
train_ids = encode(train_data)
val_ids = encode(val_data)
print(f"train has {len(train_ids):,} tokens")
print(f"val has {len(val_ids):,} tokens")

# export to bin files
train_ids = np.array(train_ids, dtype=np.uint16)
val_ids = np.array(val_ids, dtype=np.uint16)
train_ids.tofile(os.path.join(os.path.dirname(__file__), 'data', 'train.bin'))
val_ids.tofile(os.path.join(os.path.dirname(__file__), 'data', 'val.bin'))

# save the meta information as well, to help us encode/decode later
meta = {
    'vocab_size': vocab_size,
    'itos': itos,
    'stoi': stoi,
}
with open(os.path.join(os.path.dirname(__file__), 'data', 'meta.pkl'), 'wb') as f:
    pickle.dump(meta, f)
