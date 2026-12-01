"""Training-only, surface-conditioned contrast between dependency-role evidence.

The inference network is unchanged. A FIFO of detached past embeddings makes
cross-document comparisons possible with a micro batch of one (XBM, CVPR 2020).
Matched sampling follows the anti-shortcut motivation of CNC (ICML 2022); the
experimental extension compares directed endpoint summaries of the SAME
dependency relation across original source documents. No text/edge is edited.
"""

import torch
from torch import nn
import torch.nn.functional as F


class RelationContrast(nn.Module):
    def __init__(self, hidden, relations, *, scope="relation", pairing="matched", dim=64,
                 capacity=512, pairs=8, temperature=0.2, min_edges=2,
                 positive_distance=0.5, negative_distance=1.0, seed=0):
        super().__init__()
        if scope not in ("relation", "global") or pairing not in ("matched", "plain"):
            raise ValueError("Invalid contrast scope/pairing")
        self.scope, self.pairing = scope, pairing
        self.roles = relations if scope == "relation" else 1
        self.capacity, self.pairs, self.min_edges = capacity, pairs, min_edges
        self.temperature = temperature
        self.positive_distance, self.negative_distance = positive_distance, negative_distance
        self.seed, self._generators = seed, {}
        self.project = nn.Linear(2 * hidden, dim)
        # All comparisons use float32, including under mixed precision. The
        # queue is transient training state, never part of an inference model.
        self.register_buffer("keys", torch.zeros(capacity, self.roles, dim), persistent=False)
        self.register_buffer("valid", torch.zeros(capacity, self.roles, dtype=torch.bool), persistent=False)
        self.register_buffer("labels", torch.zeros(capacity, dtype=torch.long), persistent=False)
        self.register_buffer("surface", torch.zeros(capacity, 3), persistent=False)
        self.register_buffer("sample_ids", torch.full((capacity,), -1, dtype=torch.long), persistent=False)
        self.size = self.cursor = 0

    def reset_memory(self):
        self.size = self.cursor = 0

    def summarize(self, hidden, batch):
        """One vector per graph/relation; self loops do not supply edge evidence."""
        hidden = hidden.float()
        B, d = batch["B"], hidden.shape[1]
        keep = batch["src"] != batch["dst"]
        src, dst, rel = (batch[k][keep] for k in ("src", "dst", "rel"))
        if self.scope == "global":
            rel = torch.zeros_like(rel)
        key = batch["bidx"][dst] * self.roles + rel
        count = torch.bincount(key, minlength=B * self.roles).float()
        # Ordered (dependent, head) endpoints retain direction. The auxiliary
        # representation comes from the SAME final node states as pool3.
        endpoints = torch.cat((hidden[src], hidden[dst]), dim=1)
        pooled = hidden.new_zeros(B * self.roles, 2 * d).index_add_(0, key, endpoints)
        pooled = pooled / count.clamp_min(1).unsqueeze(1)
        return pooled.view(B, self.roles, 2 * d), (count >= self.min_edges).view(B, self.roles)

    def select_pairs(self, ids, labels, surface, valid, memory_ids, memory_labels,
                     memory_surface, memory_valid):
        """Return [B,R,M] masks; no test labels, same-document pairs or fallback."""
        eligible = (valid[:, :, None] & memory_valid.T[None, :, :]
                    & (ids[:, None, None] != memory_ids[None, None, :]))
        same = labels[:, None, None] == memory_labels[None, None, :]
        positive, negative = eligible & same, eligible & ~same
        if self.pairing == "matched":
            distance = (surface[:, None, :] - memory_surface[None, :, :]).square().mean(-1).sqrt()
            positive = positive & (distance[:, None, :] >= self.positive_distance)
            negative = negative & (distance[:, None, :] <= self.negative_distance)
            pos_rank, neg_rank = distance[:, None, :].expand_as(eligible), -distance[:, None, :].expand_as(eligible)
        else:
            key = str(surface.device)
            if key not in self._generators:
                self._generators[key] = torch.Generator(device=surface.device).manual_seed(self.seed)
            # A private RNG keeps auxiliary sampling out of the model/dropout RNG.
            pos_rank = torch.rand(eligible.shape, device=surface.device, generator=self._generators[key])
            neg_rank = pos_rank
        k = min(self.pairs, memory_ids.numel())
        def choose(mask, rank):
            selected = torch.zeros_like(mask)
            selected.scatter_(-1, rank.masked_fill(~mask, -torch.inf).topk(k, dim=-1).indices, True)
            return selected & mask
        return choose(positive, pos_rank), choose(negative, neg_rank)

    @torch.no_grad()
    def enqueue(self, keys, valid, ids, labels, surface):
        # Handle a micro batch larger than capacity without duplicate writes.
        keys, valid, ids, labels, surface = [x.detach()[-self.capacity:]
                                            for x in (keys, valid, ids, labels, surface)]
        count = ids.numel()
        slots = (torch.arange(count, device=ids.device) + self.cursor) % self.capacity
        self.keys[slots], self.valid[slots] = keys, valid
        self.sample_ids[slots], self.labels[slots], self.surface[slots] = ids, labels, surface
        self.cursor = (self.cursor + count) % self.capacity
        self.size = min(self.capacity, self.size + count)

    def forward(self, hidden, batch, *, active=True):
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            pooled, valid = self.summarize(hidden, batch)
            keys = F.normalize(self.project(pooled.float()), dim=-1, eps=1e-6)
            ids, labels, surface = batch["sample_ids"], batch["y"].long(), batch["surface"].float()
            loss = keys.sum() * 0.0
            stats = dict(contrast_loss=0.0, contrast_anchor_fraction=0.0,
                         contrast_positive_pairs=0.0, contrast_negative_pairs=0.0)
            if active and self.size:
                # Clone operands used by autograd before the in-place enqueue.
                bank = self.keys[:self.size].detach().clone()
                positive, negative = self.select_pairs(
                    ids, labels, surface, valid, self.sample_ids[:self.size],
                    self.labels[:self.size], self.surface[:self.size], self.valid[:self.size])
                usable = positive.any(-1) & negative.any(-1)
                if usable.any():
                    similarity = torch.einsum("brd,mrd->brm", keys, bank) / self.temperature
                    sim, pos, neg = similarity[usable], positive[usable], negative[usable]
                    terms = torch.logsumexp(sim.masked_fill(~(pos | neg), -torch.inf), dim=-1)
                    terms = terms - (sim * pos).sum(-1) / pos.sum(-1)
                    # Equal weight per document, then per supported relation;
                    # long documents do not get more auxiliary training weight.
                    all_terms = keys.new_zeros(valid.shape).masked_scatter(usable, terms)
                    loss = (all_terms.sum(-1) / usable.sum(-1).clamp_min(1)).mean()
                    stats.update(contrast_loss=float(loss.detach()),
                                 contrast_anchor_fraction=float(usable.any(-1).float().mean()),
                                 contrast_positive_pairs=float(pos.sum()) / batch["B"],
                                 contrast_negative_pairs=float(neg.sum()) / batch["B"])
            if not torch.isfinite(keys).all() or not torch.isfinite(loss):
                raise FloatingPointError("Non-finite relation-contrast embeddings/loss")
            self.enqueue(keys, valid, ids, labels, surface)
            return loss, stats
