"""Source-only preparation and integration for the V4 contrastive experiment."""

from collections import Counter
import math

import numpy as np


MODES = ("none", "global_plain", "global_matched", "relation_plain", "relation_matched")


def add_arguments(parser):
    parser.add_argument("--contrast-mode", choices=MODES, default="none")
    parser.add_argument("--contrast-weight", type=float, default=0.05)
    parser.add_argument("--contrast-dim", type=int, default=64)
    parser.add_argument("--contrast-memory", type=int, default=512)
    parser.add_argument("--contrast-pairs", type=int, default=8)
    parser.add_argument("--contrast-temperature", type=float, default=0.2)
    parser.add_argument("--contrast-min-edges", type=int, default=2)
    parser.add_argument("--contrast-positive-distance", type=float, default=0.5)
    parser.add_argument("--contrast-negative-distance", type=float, default=1.0)
    parser.add_argument("--contrast-warmup-epochs", type=int, default=1)
    parser.add_argument("--contrast-ramp-epochs", type=int, default=2)


def enabled(args):
    return getattr(args, "contrast_mode", "none") != "none"


def validate(args, *, readout, aug, message_mode, val_aug, selection, epochs):
    for key in ("contrast_dim", "contrast_memory", "contrast_pairs", "contrast_min_edges", "contrast_ramp_epochs"):
        if getattr(args, key) <= 0:
            raise ValueError(f"{key} must be positive")
    for key in ("contrast_weight", "contrast_temperature", "contrast_negative_distance"):
        if not math.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if not math.isfinite(args.contrast_positive_distance) or args.contrast_positive_distance < 0:
        raise ValueError("contrast-positive-distance must be finite and nonnegative")
    if args.contrast_warmup_epochs < 0:
        raise ValueError("contrast-warmup-epochs must be nonnegative")
    if enabled(args):
        if (readout, aug, message_mode, val_aug, selection) != ("pool3", "none", "standard", "none", "loss"):
            raise ValueError("Contrast requires pool3, standard messages, no augmentation and clean validation BCE")
        if epochs <= args.contrast_warmup_epochs:
            raise ValueError("Training must extend beyond contrast warmup")


def lexical_features(words):
    """Natural source text descriptors; never generated/edited views."""
    n = len(words)
    words = [w.lower() for w in words]
    pairs = Counter(zip(words, words[1:]))
    repeated = sum(count - 1 for count in pairs.values()) / max(1, n - 1)
    return [math.log1p(n), len(set(words)) / max(1, n), repeated]


def prepare_source(train, source):
    """Fit scale on TRAIN ONLY and verify row/label/node alignment with its cache."""
    import spacy
    import torch
    from evaluate_v3_quang import sha256
    from v3_a1_fusion import labels_from, read_source, source_digest

    rows = read_source(source)
    labels = labels_from(rows)
    if len(rows) != train.G or not np.array_equal(labels, train.y.cpu().numpy()):
        raise ValueError("Contrast source rows/labels do not match training graphs")
    nlp = spacy.load("en_core_web_sm", exclude=["tok2vec", "tagger", "parser", "ner", "attribute_ruler", "lemmatizer"])
    values = []
    for i, row in enumerate(rows):
        words = [token.text for token in nlp.make_doc(row["text"])]
        if len(words) != int(train.nn[i]):
            raise ValueError(f"Contrast source token count differs from training graph at row {i}")
        values.append(lexical_features(words))
    values = np.asarray(values, dtype=np.float32)
    mean, scale = values.mean(0), values.std(0).clip(min=1e-6)
    train.contrast_surface = torch.from_numpy(np.clip((values - mean) / scale, -5, 5))
    train.contrast_metadata = dict(
        schema="source_surface_v1", source_sha256=source_digest(source), file_sha256=sha256(source),
        samples=train.G, features=["log1p_spacy_tokens", "lowercase_type_token_ratio", "repeated_bigram_fraction"],
        mean=mean.tolist(), scale=scale.tolist(), clip=5, fitted_on="training_only",
        tokenization="en_core_web_sm tokenizer; punctuation included", spacy_version=spacy.__version__)
    print(f"Contrast: prepared {train.G} original training documents; source-only feature scaling", flush=True)


def build(args, train, device, seed):
    if not enabled(args):
        return None
    import torch
    from model.RelationContrast import RelationContrast
    if not hasattr(train, "contrast_surface") or train.contrast_surface.shape != (train.G, 3):
        raise ValueError("Prepare source-only contrast metadata before training")
    scope, pairing = args.contrast_mode.split("_")
    # Initializing an auxiliary projector must not alter the baseline dropout RNG.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 104729)
        auxiliary = RelationContrast(args.hidden, train.R, scope=scope, pairing=pairing,
            dim=args.contrast_dim, capacity=args.contrast_memory, pairs=args.contrast_pairs,
            temperature=args.contrast_temperature, min_edges=args.contrast_min_edges,
            positive_distance=args.contrast_positive_distance,
            negative_distance=args.contrast_negative_distance, seed=seed + 104729)
    return auxiliary.to(device)


def coefficient(args, epoch):
    return args.contrast_weight * min(1.0, max(0, epoch - args.contrast_warmup_epochs) / args.contrast_ramp_epochs)


def attach_batch(auxiliary, train, batch, indices):
    if auxiliary is not None:
        device = batch["x"].device
        batch["sample_ids"] = indices.to(device)
        batch["surface"] = train.contrast_surface[indices.cpu()].to(device)


def checkpoint_state(auxiliary, train):
    if auxiliary is None:
        return None
    return dict(kind="relation_contrast", inference_required=False, source=train.contrast_metadata,
                state={k: v.detach().cpu().clone() for k, v in auxiliary.state_dict().items()})
