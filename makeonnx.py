"""
Export trained model checkpoint (ckpt.pt) to ONNX format
"""

import os
import torch
from model import GPTConfig, GPT
import shutil
import onnx
import pickle
import json
from pathlib import Path

base = os.path.dirname(__file__)

# Wrapper for ONNX checkpoint
class GPTOnnxWrapper(torch.nn.Module):
  def __init__(self, model):
    super().__init__()
    self.model = model
  def forward(self, x):
    logits, _ = self.model(x)
    return logits

# Load checkpoint
out_dir = 'out'
ckpt_path = os.path.join(out_dir, 'ckpt.pt')
checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
gptconf = GPTConfig(**checkpoint['model_args'])
model = GPT(gptconf)
state_dict = checkpoint['model']
unwanted_prefix = '_orig_mod.'
clean_state_dict = {}
for k, v in state_dict.items():
    if k.startswith(unwanted_prefix):
        clean_state_dict[k[len(unwanted_prefix):]] = v
    else:
        clean_state_dict[k] = v
state_dict = clean_state_dict
model.load_state_dict(state_dict)
model.eval()
model.to('cpu')

# Prepare for conversion
onnx_model = GPTOnnxWrapper(model)
block_size = gptconf.block_size
n_embd = gptconf.n_embd
dummy_input = torch.zeros((1, block_size), dtype=torch.long)

# Export to ONNX
onnx_path = os.path.join(out_dir, 'austen-split.onnx')
torch.onnx.export(
  onnx_model,
  dummy_input,
  onnx_path,
  opset_version=18
)
print(f"Exported model to {onnx_path}")

combined_path = os.path.join(base, 'dist', 'austen.onnx')

model = onnx.load(onnx_path, load_external_data=True)
onnx.save(model, combined_path, save_as_external_data=False)

print(f"Placed combined copy at {combined_path}")


meta_pkl_path = os.path.join(base, 'data', 'meta.pkl')
meta_json_path = os.path.join(base, 'dist', 'meta.json')

with open(meta_pkl_path, 'rb') as f:
    data = pickle.load(f)

# Use the existing dictionary to build the list
# We use data['itos'].get(i) or data['itos'][i] depending on if keys are ints
itos_dict = data["itos"]
itos_list = [itos_dict[i] for i in range(len(itos_dict))]

# Prepare the clean output object
output_data = {
    "vocab_size": data.get("vocab_size", len(itos_list)),
    "itos": itos_list,
    "stoi": data["stoi"]
}

with open(meta_json_path, 'w', encoding='utf-8') as f:
    json.dump(output_data, f, indent=4, ensure_ascii=False)

print(f"Successfully converted {meta_pkl_path} to {meta_json_path}")