"""Undo and redo edits to selected Gaussian rows without copying the scene."""

from dataclasses import dataclass

import torch


@dataclass
class Edit:
    kind: str
    ids: torch.Tensor
    values: torch.Tensor
    before: int
    after: int

    @property
    def size(self):
        return sum(t.numel() * t.element_size() for t in (self.ids, self.values))


class EditHistory:
    def __init__(self):
        self.undo_stack = []
        self.redo_stack = []
        self.version = self.saved = self.sequence = 0

    def record(self, kind, ids, previous):
        self.sequence += 1
        edit = Edit(
            kind,
            ids.detach().to("cpu", torch.int64, copy=True),
            previous.detach().to("cpu", copy=True),
            self.version,
            self.sequence,
        )
        self.version = edit.after
        self.redo_stack.clear()
        self.undo_stack.append(edit)
        # Keep the latest operation even if one very large selection exceeds the budget.
        while len(self.undo_stack) > 1 and (
            len(self.undo_stack) > 12
            or sum(e.size for e in self.undo_stack) > (128 << 20)
        ):
            self.undo_stack.pop(0)

    @torch.no_grad()
    def step(self, cloud, *, redo=False):
        source, target = (
            (self.redo_stack, self.undo_stack)
            if redo
            else (self.undo_stack, self.redo_stack)
        )
        if not source:
            return None
        edit = source[-1]
        tensor = cloud._xyz if edit.kind == "move" else cloud._opacity
        ids = edit.ids.to(tensor.device)
        current = tensor[ids].cpu()
        tensor[ids] = edit.values.to(tensor.device)
        edit.values = current
        target.append(source.pop())
        self.version = edit.after if redo else edit.before
        return edit.kind
