"""Train the Quang V3 Core from legacy-domain graphs.

No test files are read during training or checkpoint selection.
"""

import argparse
import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time

from evaluate_v3_quang import (REPO, TRAINING_DOMAINS, environment, human95_threshold,
                               positive_int, sha256, write_json)
import v4_relation_contrast as contrast


def add_erasure_arguments(parser):
    parser.add_argument("--erasure-mode", choices=("none", "random", "worst"), default="none")
    parser.add_argument("--erasure-fraction", type=float, default=0.2,
                        help="Maximum fraction of nodes removed from the evidence readout")
    parser.add_argument("--erasure-weight", type=float, default=0.5,
                        help="Weight of auxiliary BCE after erasure")
    parser.add_argument("--erasure-candidates", type=positive_int, default=32,
                        help="Maximum number of graph-local candidate regions per document")


def validate_erasure_args(args, readout):
    if not 0 <= args.erasure_fraction < 1:
        raise ValueError("erasure-fraction must be in [0,1)")
    if not math.isfinite(args.erasure_weight) or args.erasure_weight < 0:
        raise ValueError("erasure-weight must be finite and nonnegative")
    if args.erasure_mode != "none" and readout != "evidence":
        raise ValueError("Erasure requires the evidence readout")


def add_edgecov_arguments(parser):
    parser.add_argument("--message-mode", choices=("standard", "edgecov", "uncentered"), default="standard")
    parser.add_argument("--edgecov-rank", type=positive_int, default=32)
    parser.add_argument("--edgecov-shrinkage", type=float, default=4.0)
    parser.add_argument("--edgecov-max-gain", type=float, default=0.25)


def validate_edgecov_args(args, readout):
    if args.message_mode != "standard" and readout != "pool3":
        raise ValueError("Edge covariance requires pool3")
    for name in ("edgecov_shrinkage", "edgecov_max_gain"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            raise ValueError(f"{name} must be finite and positive")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=("baseline",), default=["baseline"],
                        help="Retained for CLI compatibility; V3 Core has one baseline variant.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[2025, 2026])
    parser.add_argument("--graph-dir", type=Path, default=REPO / "graph_data")
    parser.add_argument("--output-dir", type=Path, default=REPO / "result/v3_baseline/model")
    parser.add_argument("--train-file", default="hc3_train")
    parser.add_argument("--val-file", default="hc3_val")
    parser.add_argument("--struct-mode", choices=("low", "high"), default="low")
    parser.add_argument("--num-rel", type=int, default=0, help="0: infer from training graph only")
    parser.add_argument("--hidden", type=positive_int, default=384)
    parser.add_argument("--num-bases", type=positive_int, default=12)
    parser.add_argument("--layers", type=positive_int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--in-dropout", type=float, default=0.1)
    parser.add_argument("--edge-drop", type=float, default=0.1)
    parser.add_argument("--struct", type=int, choices=(0, 1), default=1)
    parser.add_argument("--gfeat", type=int, choices=(0, 1), default=0)
    parser.add_argument("--readout", choices=("pool3", "evidence"), default="pool3")
    add_erasure_arguments(parser)
    add_edgecov_arguments(parser)
    contrast.add_arguments(parser)
    parser.add_argument("--aug", choices=("none", "swap", "mask", "both"), default="swap")
    parser.add_argument("--aug-max", type=float, default=0.35)
    parser.add_argument("--ema", type=int, choices=(0, 1), default=1)
    parser.add_argument("--ema-decay", type=float, default=0.998)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--wd", type=float, default=0.01)
    parser.add_argument("--epochs", type=positive_int, default=10)
    parser.add_argument("--patience", type=positive_int, default=10)
    parser.add_argument("--batch-size", type=positive_int, default=32,
                        help="Effective graphs per optimizer/EMA/scheduler step")
    parser.add_argument("--micro-batch-size", type=positive_int, default=8,
                        help="Graph donor pool size; use the same value in both variants")
    parser.add_argument("--val-batch-size", "--eval-batch-size", dest="val_batch_size",
                        type=positive_int, default=64,
                        help="Also controls the donor pool of the fixed validation swap proxy")
    parser.add_argument("--select", choices=("lossaug", "loss", "acc", "auc"), default="lossaug")
    parser.add_argument("--select-start-epoch", type=positive_int, default=1,
                        help="First epoch eligible for checkpoint selection; share this with ablation controls")
    parser.add_argument("--val-aug", choices=("swap", "none"), default="swap",
                        help="Use none with select=loss for strictly clean validation")
    parser.add_argument("--amp", type=int, choices=(0, 1), default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=False,
                        help="Require deterministic algorithms (default: off). Seeds still control the sampler and initialization.")
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def configure_determinism(enabled=True):
    """Configure this process before any CUDA work, not only the notebook parent.

    Seed selection remains in set_seed(). Unsupported deterministic operations
    raise an error instead of silently running a nondeterministic alternative.
    """
    import torch

    if enabled:
        workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if workspace not in (":4096:8", ":16:8"):
            if torch.cuda.is_initialized():
                raise RuntimeError("Enable determinism before initializing CUDA; restart the Python process")
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(enabled, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = enabled
    return {
        "enabled": torch.are_deterministic_algorithms_enabled(),
        "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
    }


def validate_args(args):
    validate_erasure_args(args, args.readout)
    validate_edgecov_args(args, args.readout)
    contrast.validate(args, readout=args.readout, aug=args.aug, message_mode=args.message_mode,
                      val_aug=args.val_aug, selection=args.select, epochs=args.epochs)
    if not 1 <= args.select_start_epoch <= args.epochs:
        raise ValueError("select-start-epoch must be between 1 and epochs")
    if contrast.enabled(args) and args.select_start_epoch <= args.contrast_warmup_epochs:
        raise ValueError("select-start-epoch must follow contrast warmup; use the same epoch for baseline controls")
    if args.select == "lossaug" and args.val_aug == "none":
        raise ValueError("lossaug selection requires --val-aug swap")
    if args.readout == "evidence" and args.gfeat:
        raise ValueError("Evidence readout requires --gfeat 0")
    pairs = {(item["train_file"], item["val_file"]) for item in TRAINING_DOMAINS.values()}
    if (args.train_file, args.val_file) not in pairs:
        raise ValueError("Use a supported train/validation pair from TRAINING_DOMAINS")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.variants)) != len(args.variants):
        raise ValueError("Seeds/variants must not contain duplicates")
    for name in ("dropout", "in_dropout", "edge_drop", "aug_max"):
        if not 0 <= getattr(args, name) <= 1:
            raise ValueError(f"{name} must be in [0,1]")
    for name in ("lr",):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if not math.isfinite(args.wd) or args.wd < 0 or not 0 <= args.ema_decay < 1 or args.num_rel < 0:
        raise ValueError("Invalid weight decay, EMA decay or relation count")
    if args.micro_batch_size > args.batch_size:
        raise ValueError("micro-batch-size must not exceed batch-size")


def effective_readout(args, variant):
    return args.readout


def build_model(args, variant, R):
    from model.QuangV3 import Net
    if args.readout == "evidence":
        from model.EvidenceErasure import EvidenceNet as Net

    kwargs = dict(d=args.hidden, nb=args.num_bases, L=args.layers, p=args.dropout,
                  p_in=args.in_dropout, edge_drop=args.edge_drop,
                  use_struct=bool(args.struct), use_gfeat=bool(args.gfeat),
                  readout=effective_readout(args, variant), aug=args.aug,
                  aug_max=args.aug_max, mode=args.struct_mode)
    if getattr(args, "message_mode", "standard") != "standard":
        from model.EdgeCovariance import EdgeCovarianceNet as Net
        kwargs.update(message_mode=args.message_mode, edgecov_rank=args.edgecov_rank,
                      edgecov_shrinkage=args.edgecov_shrinkage, edgecov_max_gain=args.edgecov_max_gain)
    return Net(R, **kwargs)


def training_forward(model, batch, args, aug_mode=None, *, auxiliary=None, epoch=1):
    if args.readout == "evidence":
        return model.training_objective(
            batch, mode=args.erasure_mode, fraction=args.erasure_fraction,
            weight=args.erasure_weight, candidates=args.erasure_candidates, aug_mode=aug_mode)
    import torch.nn.functional as F
    if auxiliary is not None:
        if aug_mode:
            raise ValueError("Contrast uses original source graphs only")
        h = model.encode_nodes(batch)
        logits = model.read_nodes(h, batch)
        bce = F.binary_cross_entropy_with_logits(logits.float(), batch["y"])
        coefficient = contrast.coefficient(args, epoch)
        extra, stats = auxiliary(h, batch, active=coefficient > 0)
        stats.update(classification_bce=float(bce.detach()), contrast_weight=coefficient)
        return logits, bce + coefficient * extra, stats
    logits = model(batch, aug_mode=aug_mode)
    return logits, F.binary_cross_entropy_with_logits(logits.float(), batch["y"]), {}


def load_graph(path, source, R, mode):
    """Validate original cache schema and exact source label order, then keep on CPU."""
    import numpy as np
    import torch
    from model import QuangV3 as v3

    original_load = v3._load_pickle

    def checked_load(filename):
        raw = original_load(filename)
        if not isinstance(raw, dict):
            raise ValueError("Use dictionary caches from building_graph.py")
        if any(key in raw for key in ("encoder_metadata", "schema_version", "all_cls_embeddings",
                                      "all_quality", "quality_features")):
            raise ValueError("Use legacy V1 graphs, not aligned/V2 caches")
        for x, edge, rel in zip(raw["all_token_embeddings"], raw["all_edge_index"], raw["all_edge_type"]):
            edge, rel = torch.as_tensor(edge), torch.as_tensor(rel)
            if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != 768:
                raise ValueError("Invalid legacy node embeddings; do not use aligned/V2 graphs")
            if edge.shape != (2, rel.numel()) or rel.numel() == 0:
                raise ValueError("Invalid relation/edge shapes")
            if int(rel.min()) < 0 or int(edge.min()) < 0 or int(edge.max()) >= x.shape[0]:
                raise ValueError("Invalid relation/edge indices")
            if R and int(rel.max()) >= R:
                raise ValueError("Validation relation IDs exceed training R; refusing silent clipping")
        sizes = [len(raw[k]) for k in ("all_token_embeddings", "all_edge_index", "all_edge_type", "y")]
        if len(set(sizes)) != 1:
            raise ValueError("Cache arrays have different numbers of samples")
        return raw

    v3._load_pickle = checked_load
    try:
        ds = v3.GraphSet(str(path), R=R or None, mode=mode, store_dev="cpu")
    finally:
        v3._load_pickle = original_load
    expected = []
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                label = json.loads(line)["label"]
                expected.append(int(label) if isinstance(label, (int, float)) else int("human" in str(label).lower()))
    if not np.array_equal(ds.y.numpy(), expected) or set(expected) != {0, 1}:
        raise ValueError("Cache/source labels or counts differ; rebuild with building_graph.py")
    return ds


def validation_loss(probabilities, truth):
    import numpy as np

    p = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return float(-(truth * np.log(p) + (1 - truth) * np.log(1 - p)).mean())


def atomic_save(payload, path):
    import torch

    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def signature(args, variant, seed, data_hashes):
    config = vars(args).copy()
    for key in ("variants", "seeds", "output_dir", "graph_dir", "skip_completed", "overwrite"):
        config.pop(key)
    config["effective_readout"] = effective_readout(args, variant)
    code = {str(p.relative_to(REPO)): sha256(p) for p in (
        Path(__file__), REPO / "model/QuangV3.py", REPO / "model/EvidenceErasure.py",
        REPO / "model/EdgeCovariance.py",
        REPO / "model/RelationContrast.py", REPO / "v4_relation_contrast.py",
        REPO / "building_graph.py", REPO / "dep_vocab.py",
        REPO / "dep_vocab.json",
    )}
    record = dict(config=config, variant=variant, seed=seed, data=data_hashes,
                  code_sha256=code, environment=environment())
    digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    return digest, record


def completed_run(path, record_path, run_signature):
    if not path.is_file() or not record_path.is_file():
        return False
    record = json.loads(record_path.read_text(encoding="utf-8"))
    return (record.get("complete") is True and record.get("run_signature") == run_signature
            and record.get("checkpoint_sha256") == sha256(path))


def train_one(args, variant, seed, train, val, run_signature, provenance):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from model.QuangV3 import predict, set_seed
    from evaluate_v3_quang import score_probabilities

    device = torch.device(args.device)
    set_seed(seed)
    model = build_model(args, variant, train.R).to(device)
    teacher = copy.deepcopy(model).eval() if args.ema else None
    auxiliary = contrast.build(args, train, device, seed)
    parameters = list(model.parameters()) + (list(auxiliary.parameters()) if auxiliary is not None else [])
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = math.ceil(train.G / args.batch_size)
    total = steps_per_epoch * args.epochs
    warm = max(1, int(total * 0.05))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / warm if s < warm else
        0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))) * 0.95 + 0.05,
    )
    amp = bool(args.amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    gm = train.GF.float().mean(0).cpu()
    gs = train.GF.float().std(0).cpu().clamp_min(1e-6)
    checkpoint_path = args.output_dir / f"v3_{variant}_seed{seed}.pt"
    record_path = checkpoint_path.with_suffix(".train.json")
    saved_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    saved_args.update(seeds=[seed], cons=0.0, readout=effective_readout(args, variant))
    history, best_score, best_epoch, bad, step = [], float("inf"), 0, 0, 0
    start = time.time()
    sampler_generator = torch.Generator(device="cpu").manual_seed(seed)
    print(f"{variant} seed={seed} | R={train.R} mode={args.struct_mode} | "
          f"effective batch={args.batch_size}, micro={args.micro_batch_size}", flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        if auxiliary is not None:
            auxiliary.reset_memory()
        permutation = torch.randperm(train.G, generator=sampler_generator)
        epoch_loss = 0.0
        evidence_stats = {}
        for offset in range(0, train.G, args.batch_size):
            indices = permutation[offset:offset + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            for micro in indices.split(args.micro_batch_size):
                batch = train.batch(micro, device, gm, gs)
                contrast.attach_batch(auxiliary, train, batch, micro)
                weight = batch["B"] / indices.numel()
                branch_weight = 0.5 if args.aug != "none" else 1.0
                # Release clean activations BEFORE the augmented forward. The
                # effective step still averages all examples/branches exactly.
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    clean, clean_loss, stats = training_forward(model, batch, args, auxiliary=auxiliary, epoch=epoch)
                for key, value in stats.items():
                    evidence_stats[key] = evidence_stats.get(key, 0.0) + float(value) * batch["B"] * branch_weight
                scaler.scale(weight * branch_weight * clean_loss).backward()
                epoch_loss += branch_weight * float(clean_loss.detach()) * batch["B"]
                del clean, clean_loss
                if args.aug != "none":
                    with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                        noisy, noisy_loss, stats = training_forward(model, batch, args, aug_mode=args.aug)
                    for key, value in stats.items():
                        evidence_stats[key] = evidence_stats.get(key, 0.0) + float(value) * batch["B"] * 0.5
                    scaler.scale(weight * 0.5 * noisy_loss).backward()
                    epoch_loss += 0.5 * float(noisy_loss.detach()) * batch["B"]
                    del noisy, noisy_loss
                del batch
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                schedule.step()
                step += 1
                if teacher is not None:
                    decay = min(args.ema_decay, (1 + step) / (10 + step))
                    with torch.no_grad():
                        for target, current in zip(teacher.parameters(), model.parameters()):
                            target.mul_(decay).add_(current.detach(), alpha=1 - decay)
        if auxiliary is not None and contrast.coefficient(args, epoch) > 0 and not evidence_stats.get("contrast_anchor_fraction", 0):
            raise RuntimeError("No eligible contrast pairs in this epoch; check source support and pairing settings")
        evaluation = teacher if teacher is not None else model
        p = predict(evaluation, val, device, gm, gs, bs=args.val_batch_size, amp=amp)
        p_swap = (predict(evaluation, val, device, gm, gs, bs=args.val_batch_size, amp=amp, aug_mode="swap")
                  if args.val_aug == "swap" else None)
        truth = val.y.numpy().astype(int)
        metrics = score_probabilities(truth, p, 0.5)
        clean_loss = validation_loss(p, truth)
        swap_loss = validation_loss(p_swap, truth) if p_swap is not None else None
        score = {"lossaug": clean_loss + (swap_loss or 0.0), "loss": clean_loss,
                 "acc": -metrics["accuracy"], "auc": -metrics["auc"]}[args.select]
        if not math.isfinite(epoch_loss) or not math.isfinite(score):
            raise FloatingPointError("Non-finite loss; no completed checkpoint will be marked")
        history.append(dict(epoch=epoch, train_loss=epoch_loss / train.G, val_loss=clean_loss,
                            val_swap_loss=swap_loss, selection_score=score, **metrics,
                            evidence={k: v / train.G for k, v in evidence_stats.items()}))
        improved = epoch >= args.select_start_epoch and score < best_score - 1e-6
        if improved:
            raw_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            ema_state = {
                k: v.detach().cpu().clone()
                for k, v in evaluation.state_dict().items()
            }
            best_score, best_epoch, bad = score, epoch, 0
            thresholds = np.linspace(0.05, 0.95, 91)
            accuracies = np.array([((p >= threshold) == truth).mean() for threshold in thresholds])
            threshold = float(np.median(thresholds[accuracies >= accuracies.max() - 1e-9]))
            state = {k: v.detach().cpu().clone() for k, v in evaluation.state_dict().items()}
            atomic_save(dict(
                state=ema_state,raw_state=raw_state, args=saved_args, R=train.R, gm=gm, gs=gs, thr=threshold,
                human95_threshold=human95_threshold(truth, p),
                method=f"v3_{variant}", struct_mode=args.struct_mode, best_epoch=best_epoch,
                training_complete=False,
                run_signature=run_signature, provenance=provenance,
                training_auxiliary=contrast.checkpoint_state(auxiliary, train),
            ), checkpoint_path)
            del state
        elif epoch >= args.select_start_epoch:
            bad += 1
        write_json(record_path, dict(complete=False, run_signature=run_signature,
                                    provenance=provenance, best_epoch=best_epoch, history=history))
        swap_display = "off" if swap_loss is None else f"{swap_loss:.4f}"
        print(f"Epoch {epoch:02d} | loss {epoch_loss/train.G:.4f} | val {clean_loss:.4f} "
              f"swap {swap_display} | acc {metrics['accuracy']:.4f} | "
              f"({'best' if improved else 'keep'})", flush=True)
        if bad >= args.patience:
            break
    finished = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    finished["training_complete"] = True
    atomic_save(finished, checkpoint_path)
    del finished
    write_json(record_path, dict(complete=True, run_signature=run_signature,
                                checkpoint_sha256=sha256(checkpoint_path), provenance=provenance,
                                best_epoch=best_epoch, selection=args.select, history=history,
                                train_seconds=time.time() - start))
    print(f"Saved: {checkpoint_path}", flush=True)
    del model, teacher, optimizer, scaler, schedule
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main(argv=None):
    args = build_parser().parse_args(argv)
    validate_args(args)
    args.determinism = configure_determinism(args.deterministic)
    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU, or explicitly use --device cpu")
    args.graph_dir, args.output_dir = args.graph_dir.resolve(), args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    domain = next(item for item in TRAINING_DOMAINS.values()
                  if (item["train_file"], item["val_file"]) == (args.train_file, args.val_file))
    sources = [REPO / domain["train_source"], REPO / domain["val_source"]]
    graphs = [args.graph_dir / f"{name}.pkl" for name in (args.train_file, args.val_file)]
    data_hashes = {str(p): sha256(p) for p in sources + graphs}
    pending = []
    for variant in args.variants:
        for seed in args.seeds:
            path = args.output_dir / f"v3_{variant}_seed{seed}.pt"
            record_path = path.with_suffix(".train.json")
            sig, provenance = signature(args, variant, seed, data_hashes)
            if args.skip_completed and completed_run(path, record_path, sig):
                print(f"Skip completed: {path.name}", flush=True)
            elif (path.exists() or record_path.exists()) and not args.overwrite:
                raise FileExistsError(f"Incomplete/different run: {path}. Use a new output directory "
                                      "or --overwrite; a saved best epoch is not proof training finished.")
            else:
                pending.append((variant, seed, sig, provenance))
    if not pending:
        return
    train = load_graph(graphs[0], sources[0], args.num_rel, args.struct_mode)
    val = load_graph(graphs[1], sources[1], train.R, args.struct_mode)
    if contrast.enabled(args):
        contrast.prepare_source(train, sources[0])
    for variant, seed, sig, provenance in pending:
        train_one(args, variant, seed, train, val, sig, provenance)


if __name__ == "__main__":
    main()
