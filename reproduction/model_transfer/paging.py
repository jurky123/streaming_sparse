"""Page64 geometry for the BF16 streaming model ports, in KV window order."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PageLayout:
    # Partitions are split before paging so no exact anchor page contains history.
    anchor_tokens: int
    history_tokens: int
    current_tokens: int

    @property
    def lengths(self):
        full, prefix = divmod(self.history_tokens, self.current_tokens)
        return (
            self.anchor_tokens,
            prefix,
            *(self.current_tokens for _ in range(full)),
            self.current_tokens,
        )

    @property
    def pages(self):
        counts = [(n + 63) // 64 for n in self.lengths]
        return counts[0], sum(counts[1:-1]), counts[-1]

    def pack(self, tensor):
        """Return page-major [B,P,64,H,D] KV and [P,64] valid-token mask."""
        chunks = []
        masks = []
        for part in tensor.split(self.lengths, dim=1):
            b, length, h, d = part.shape
            n = (length + 63) // 64
            if n:
                pad = part.new_zeros(b, n * 64 - length, h, d)
                chunks.append(torch.cat((part, pad), 1).reshape(b, n, 64, h, d))
                masks.append(
                    torch.arange(n * 64, device=tensor.device).reshape(n, 64) < length
                )
        return torch.cat(chunks, dim=1), torch.cat(masks)

    def slots(self, budget_fraction, current_share):
        _, history, current = self.pages
        total = max(1, int((history + current) * budget_fraction + 1e-9))
        current_slots = min(
            current, max(1, total - history, round(current_share * total))
        )
        return total - current_slots, current_slots

    def route(self, risk, budget_fraction=0.10, current_share=0.42):
        """Uniform A quotas on [head,current query tile,page] Risk scores."""
        anchor, history, current = self.pages
        if risk.shape[1:] != (current, anchor + history + current):
            raise ValueError("risk dimensions disagree with query tiles and KV pages")
        history_slots, current_slots = self.slots(budget_fraction, current_share)
        current_start = anchor + history
        own = torch.arange(current, device=risk.device) + current_start
        own = own.expand(risk.shape[0], -1)
        mask = torch.zeros_like(risk, dtype=torch.bool)
        mask[..., :anchor] = True
        for start, stop, slots in (
            (anchor, current_start, history_slots),
            (current_start, risk.size(-1), current_slots),
        ):
            scores = risk[..., start:stop]
            if start == current_start and stop > start:
                scores = scores.scatter(-1, (own - start).unsqueeze(-1), torch.inf)
            indices = scores.argsort(dim=-1, descending=True, stable=True)[..., :slots]
            mask[..., start:stop].scatter_(-1, indices, True)
        return mask, own
