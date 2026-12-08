"""Episode-bounded, executed-action windows from the platform reader."""

import numpy as np
import torch
from torch.utils.data import default_collate

from alohamini.learning.data import AlohaMiniDataset
from alohamini.rl.replay import UniformReplaySampler


class QReplay:
    def __init__(
        self,
        root,
        config,
        *,
        episodes=None,
        successful_demonstrations=False,
        allow_unannotated=False,
        seed=42,
    ):
        c = config
        self.h = h = c.h
        cameras = [key.removeprefix("observation.images.") for key in c.camera_keys]
        self.data = d = AlohaMiniDataset(
            root,
            state="none",
            episodes=episodes,
            cameras=cameras,
            image_size=(c.image_resize_h, c.image_resize_w),
            include_task=True,
            allow_unannotated=allow_unannotated,
            return_uint8=True,
            annotation_fields={}
            if successful_demonstrations
            else {"next.reward": True, "next.done": True, "next.truncated": False},
        )
        self.successful = successful_demonstrations
        if successful_demonstrations and "next.reward" in d.info["features"]:
            raise ValueError("Use recorded rewards for a scored dataset")
        valid = set(d.sample_indices)
        self.rows = []
        self.ends = {}
        for first in d.sample_indices:
            stop = d.segment_ends[first]
            if stop not in self.ends:
                end = stop - 1
                while end >= d.segment_starts[first] and end not in valid:
                    end -= 1
                self.ends[stop] = end
            last = self.ends[stop]
            end = min(first + 2 * h - 1, last)
            if not all(i in valid for i in range(first, end + 1)):
                continue
            # A timeout lacks a following executed chunk for on-data TD.
            if (
                first + 2 * h - 1 > last
                and not self.successful
                and (not self.flag(last, "next.done") or self.flag(last, "next.truncated"))
            ):
                continue
            self.rows.append((first, last))
        self.sampler = UniformReplaySampler(
            len(self.rows),
            lambda ids: default_collate([self.window(int(i)) for i in ids]),
            seed=seed,
        )

    def flag(self, i, key):
        return bool(np.asarray(self.data.rows[i].get(key, False)).item())

    def window(self, index):
        first, last = self.rows[index]
        d, h = self.data, self.h
        next_i = min(first + h, last)
        out = {
            k: torch.stack([d._value(first, k), d._value(next_i, k)])
            for k in d.input_features
            if k.startswith("observation.images.")
        }
        rewards = torch.zeros(h)
        for j in range(min(h, last - first + 1)):
            rewards[j] = (
                float(first + j == last)
                if self.successful
                else float(np.asarray(d.rows[first + j]["next.reward"]).item())
            )
        out.update(
            task=d.rows[first]["task"],
            action=torch.stack([d._value(min(first + i, last), "action") for i in range(2 * h)]),
            reward=rewards,
            bootstrap=first + h <= last,
        )
        return out

    def sample(self, batch_size):
        return self.sampler.sample(batch_size)
