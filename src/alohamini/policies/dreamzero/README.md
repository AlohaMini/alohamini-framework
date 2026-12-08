# DreamZero (AgiBot 14B)

Prepare the 10 checkpoint shards (about 46 GB total) and UMT5 tokenizer. Select three RGB cameras in head, left wrist, right wrist order. A sample needs a task, current state and 48 consecutive controls.

```bash
BASE=~/Alohamini_workspace/pretrained
hf download GEAR-Dreams/DreamZero-AgiBot --revision a8e108456e537ab30e7e84523d41d12a7e739ca5 \
  --include 'config.json' '*.safetensors' '*.safetensors.index.json' --local-dir "$BASE/dreamzero-agibot"
hf download google/umt5-xxl --include '*.model' '*.json' --local-dir "$BASE/umt5_tokenizer"
alohamini train --policy.type dreamzero --policy.path "$BASE/dreamzero-agibot" \
  --policy.assets_path "$BASE/umt5_tokenizer" --dataset.root "$DATASET" --output_dir "$RUN" \
  --cameras '["forward","wrist_left","wrist_right"]' --batch_size 1
```

The layout uses three 176×320 tiles and a blank fourth tile. Training uses nine frames per block, the current state and the dataset's recorded actions. Motor projections start fresh. Inference rebuilds the current visual context and jointly denoises one video/action block with 16 conditional Euler steps. Full-size training requires sufficient host memory for model initialization and device memory for trainable weights, optimizer state and activations.
