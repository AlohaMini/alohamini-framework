"""Current and historical commands share one fitted coordinate transform."""

from alohamini.policies.chunk import TaskProcessor


class JAMProcessor(TaskProcessor):
    def __call__(self, batch):
        result = super().__call__(batch)
        if "past_action" in batch:
            result["past_action"] = self.numeric({"action": batch["past_action"]})["action"]
        return result
