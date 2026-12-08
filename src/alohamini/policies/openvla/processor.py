"""Single-view Prismatic prompt, RGB preprocessing and recorded action statistics."""

from copy import deepcopy

import torch
from PIL import Image
from torchvision.transforms import RandomResizedCrop
from torchvision.transforms import functional as TVF

from alohamini.learning.resources import local_tokenizer
from alohamini.policies.chunk import TaskProcessor


class OpenVLAProcessor(TaskProcessor):
    def __init__(self, model, stats, device):
        config = model.config
        self.model = model
        # Keep rare but valid recorded commands when q01 == q99 (e.g. a gripper).
        stats = deepcopy(stats)
        action = stats["action"]
        for i, (lo, hi) in enumerate(zip(action["q01"], action["q99"], strict=True)):
            if lo == hi and not config.openx_action_order:
                action["q01"][i], action["q99"][i] = action["min"][i], action["max"][i]
        self.constant_axes = None
        if config.openx_action_order:
            # Q01=-1, Q99=1 leaves the explicitly declared OXE gripper unchanged.
            action["q01"][-1], action["q99"][-1] = -1.0, 1.0
            self.constant_axes = torch.as_tensor(action["min"], device=device) == torch.as_tensor(
                action["max"], device=device
            )
        super().__init__(config, stats, device)
        self.tokenizer = local_tokenizer(config.assets_path)
        if self.tokenizer.vocab_size != config.action_vocab_size or any(
            getattr(self.tokenizer, key) != config.text_config.get(key, default)
            for key, default in (("bos_token_id", 1), ("eos_token_id", 2), ("pad_token_id", None))
        ):
            raise ValueError("OpenVLA tokenizer and Llama vocabulary/special tokens disagree")
        self.tokenizer.padding_side = "right"
        self.camera = next(iter(config.image_features))
        self.side = config.image_sizes[0]

    def _image(self, frame):
        image = TVF.to_pil_image(frame.cpu()).resize(
            (self.side, self.side), Image.Resampling.BICUBIC
        )
        if self.model.training and self.model.config.image_augmentation:
            crop = RandomResizedCrop.get_params(image, (0.9, 0.9), (1.0, 1.0))
            image = TVF.resized_crop(image, *crop, [self.side, self.side])
            rgb = (TVF.to_tensor(image) + torch.empty(()).uniform_(-0.2, 0.2)).clamp(0, 1)
            rgb = TVF.adjust_contrast(rgb, torch.empty(()).uniform_(0.8, 1.2).item())
            rgb = TVF.adjust_saturation(rgb, torch.empty(()).uniform_(0.8, 1.2).item())
            return TVF.adjust_hue(rgb, torch.empty(()).uniform_(-0.05, 0.05).item())
        return TVF.to_tensor(image)

    def __call__(self, batch):
        tasks = batch.get("task")
        pixels = batch[self.camera]
        if (
            not isinstance(tasks, (tuple, list))
            or len(tasks) != len(pixels)
            or any(not isinstance(task, str) or not task.strip() for task in tasks)
        ):
            raise ValueError("OpenVLA requires one nonempty instruction per image")
        prompts = [
            f"In: What action should the robot take to {task.strip().lower()}?\nOut: "
            for task in tasks
        ]
        tokens = self.tokenizer(prompts, padding=True, return_tensors="pt")
        result = self.numeric({k: v for k, v in batch.items() if k not in ("task", self.camera)})
        if self.constant_axes is not None and "action" in result:
            result["action"] = result["action"].masked_fill(self.constant_axes, 0)
        if pixels.dtype != torch.uint8:
            if not torch.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 1:
                raise ValueError("OpenVLA requires RGB uint8 or floats in [0,1]")
            pixels = pixels.mul(255).round().byte()
        rgb = torch.stack([self._image(frame) for frame in pixels]).to(self.numeric.device)
        config = self.model.config
        result["pixel_values"] = torch.cat(
            [
                TVF.normalize(rgb, mean, std)
                for mean, std in zip(config.image_mean, config.image_std, strict=True)
            ],
            dim=1,
        )
        result.update(tokens.to(self.numeric.device))
        return result
