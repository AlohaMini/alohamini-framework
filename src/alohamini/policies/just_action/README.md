# Just Action Models (Wan)

Download the Wan policy and prepare the [FastWAM frozen VAE, text encoder and tokenizer](../fastwam/README.md). Select an external camera and a wrist camera. Training requires instructions and future RGB frames.

```bash
BASE=~/Alohamini_workspace/pretrained
hf download y0urOy/JAM --revision edcaa3976e2732523b409c0cabbb1c92ab2fd5ba \
  --include 'libero/wan/checkpoints/step_020000.pt' --local-dir "$BASE/just-action"
alohamini train --policy.type just_action --dataset.root "$DATASET" --output_dir "$RUN" \
  --policy.path "$BASE/just-action/libero/wan/checkpoints/step_020000.pt" \
  --policy.vae_model_id "$BASE/wan22_assets" --policy.text_encoder_model_id "$BASE/wan22_assets" \
  --policy.tokenizer_model_id "$BASE/umt5_tokenizer" --cameras '["forward","wrist_right"]'
```

The default trains a 32-step action chunk. Layer 18 predicts future frozen VAE features at offsets 1 and 2 with weight 0.6. Inference uses current views, task and state and executes 10 actions per replan. Motor input/output and proprioception projections are initialized for the target robot. Native checkpoints require the frozen asset paths to stay accessible.
