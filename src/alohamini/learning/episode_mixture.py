"""Equal sampling of windows from two episode pools for step-based fine-tuning."""

import random
from bisect import bisect_right
from itertools import accumulate

from alohamini.learning.data_index import batches_per_epoch
from alohamini.learning.streaming import episode_ranges


class EqualPoolBatchSampler:
    """Uniform windows with replacement in each pool, balanced across the global batch.

    A draw depends only on the seed and absolute batch number, including after a
    distributed resume. A shared episode can legitimately belong to both pools.
    """

    def __init__(self, samples, batch_size, seed, rank, world_size, drop_last, consumed, *, pools):
        self.batch_size, self.world_size, self.rank = batch_size, world_size, rank
        self.drop_last, self.seed = drop_last, seed
        self.batches = batches_per_epoch(len(samples), batch_size, world_size, drop_last)
        # Sampling with replacement always produces complete global batches.
        self.size = self.batches * batch_size * world_size
        self.epoch, self.offset = divmod(consumed, self.batches)
        ranges = {
            samples.locations[samples.sample_indices[start]][0]: (start, end)
            for start, end in episode_ranges(samples)
        }
        self.pools = []
        for episodes in pools:
            if missing := set(episodes).difference(ranges):
                raise ValueError(
                    f"No trainable windows in replay/selected episodes {sorted(missing)}"
                )
            starts, stops = zip(*(ranges[i] for i in episodes), strict=True)
            ends = tuple(
                accumulate(stop - start for start, stop in zip(starts, stops, strict=True))
            )
            self.pools.append((starts, ends))

    def __len__(self):
        return self.batches

    def __iter__(self):
        epoch, offset = self.epoch, self.offset
        self.epoch += 1
        self.offset = 0
        width = self.batch_size * self.world_size
        for index in range(offset, self.batches):
            number = epoch * self.batches + index
            rng = random.Random(f"{self.seed}/{number}")
            batch = []
            for position in range(width):
                starts, ends = self.pools[(number * width + position) % 2]
                draw = rng.randrange(ends[-1])
                segment = bisect_right(ends, draw)
                batch.append(starts[segment] + draw - (ends[segment - 1] if segment else 0))
            rng.shuffle(batch)
            start = self.rank * self.batch_size
            yield batch[start : start + self.batch_size]
