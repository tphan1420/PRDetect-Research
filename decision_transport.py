"""Edit provenance and first-order decision transport. No encoder downloads here."""
import random
import torch
import torch.nn.functional as F


def edit_text(doc, vocabulary, kind, rate, rng):
    """Preserve original whitespace and map exact surviving spans, never word strings.

    Repeated copies and inserted/replaced tokens deliberately have no original ID.
    Parsing the returned text can split/merge tokens; align_spans excludes those.
    """
    eligible = [t.i for t in doc if t.is_alpha and len(t.text) > 1]
    count = min(len(eligible), max(1, round(len(eligible) * rate))) if eligible else 0
    if kind == 'delete':
        count = min(count, max(0, len(eligible) - 1))
    chosen = set(rng.sample(eligible, count))
    parts, spans, offset = [], {}, 0
    def append(text):
        nonlocal offset
        parts.append(text)
        offset += len(text)
    for t in doc:
        selected = t.i in chosen
        if selected and kind == 'insert':
            append(rng.choice(vocabulary) + ' ')
        if selected and kind == 'delete':
            append(t.whitespace_)
            continue
        if selected and kind == 'replace':
            append(rng.choice(vocabulary))
        else:
            spans[(offset, offset + len(t.text))] = (t.i, t.text)
            append(t.text)
        if selected and kind == 'repeat':
            append(' ' + t.text)
        append(t.whitespace_)
    return ''.join(parts), spans


def align_spans(edited_doc, spans):
    pairs = []
    for t in edited_doc:
        old = spans.get((t.idx, t.idx + len(t.text)))
        if old is not None and old[1] == t.text:
            pairs.append((old[0], t.i))
    return torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)


def transport_loss(student, teacher, gradient, pairs, mode):
    if pairs.numel() == 0:
        return student.sum() * 0
    old, new = pairs.to(student.device).unbind(1)
    delta = student[new] - teacher.to(student.device)[old].detach()
    if mode == 'full':
        return F.smooth_l1_loss(delta, torch.zeros_like(delta))
    g = gradient.to(student.device)[old].detach()
    norms = g.norm(dim=1)
    valid = norms > 1e-8
    if not valid.any():
        return student.sum() * 0
    projected = (delta[valid] * (g[valid] / norms[valid, None])).sum(1)
    return F.smooth_l1_loss(projected, torch.zeros_like(projected))


def collate(graphs, device):
    xs, src, dst, rel, groups, ys, offsets = [], [], [], [], [], [], [0]
    for i, g in enumerate(graphs):
        xs.append(g['x'])
        src.append(g['src'] + offsets[-1]); dst.append(g['dst'] + offsets[-1])
        rel.append(g['rel']); groups.append(torch.full((len(g['x']),), i, dtype=torch.long))
        ys.append(g['y']); offsets.append(offsets[-1] + len(g['x']))
    batch = dict(x=torch.cat(xs).float(), src=torch.cat(src), dst=torch.cat(dst),
                 rel=torch.cat(rel), bidx=torch.cat(groups), y=torch.tensor(ys).float(), B=len(graphs))
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}, offsets
