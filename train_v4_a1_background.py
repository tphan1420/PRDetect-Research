"""Fit a clean-HC3 density readout using frozen A1 node representations."""
import argparse
import gc
import json
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

import evaluate_v3_quang as ev
from model.A1Background import BackgroundReadout
from v3_a1_fusion import AlignedScorer, labels_from, read_source, source_digest
from v4 import CheckpointPair


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def extract(scorer, graph, source, cache, signature):
    path = cache / f"{source.stem}.pt"
    expected = dict(signature=signature, source_sha256=source_digest(source))
    if path.exists():
        stored = torch.load(path, map_location="cpu", weights_only=True)
        if stored["metadata"] == expected:
            return stored["documents"]
    rows = read_source(source)
    documents = []
    for i, (doc, label) in enumerate(zip(scorer.nlp.pipe([r["text"] for r in rows], batch_size=16), labels_from(rows))):
        with torch.inference_mode():
            x, edges, rel = scorer.aligned_graph(doc)
            h = graph.conv2(graph.conv1(x, edges, rel).relu(), edges, rel).relu()
            documents.append(dict(h=h.cpu().float(), original_logit=graph.fc(h).mean().cpu(), label=int(label)))
        if (i + 1) % 100 == 0:
            print(f"{source.stem}: {i+1}/{len(rows)}", flush=True)
    save(path, dict(metadata=expected, documents=documents))
    return documents


def fit_densities(train, args):
    rng = np.random.default_rng(args.seed)
    # Equal document and class contribution, including short documents.
    pools = []
    for label in (0, 1):
        documents = [d for d in train if d["label"] == label]
        if not documents:
            raise ValueError("Both labels must occur in HC3 train")
        nodes = [d["h"][rng.choice(len(d["h"]), args.nodes_per_doc,
                                   replace=len(d["h"]) < args.nodes_per_doc)].numpy() for d in documents]
        pools.append(np.concatenate(nodes))
    size = min(map(len, pools))
    pools = [x[rng.choice(len(x), size, replace=False)] for x in pools]
    pooled = np.concatenate(pools)
    pca = PCA(n_components=args.dim, whiten=True, svd_solver="full").fit(pooled)
    projection = pca.components_.T / np.sqrt(np.maximum(pca.explained_variance_, 1e-6))
    z = (pooled - pca.mean_) @ projection
    head = BackgroundReadout(input_dim=pooled.shape[1], dim=args.dim, components=args.components,
                             epsilon=args.epsilon, clip=args.clip, background_scale=args.background_scale,
                             mode=args.mode)
    with torch.no_grad():
        head.center.copy_(torch.from_numpy(pca.mean_))
        head.projection.copy_(torch.from_numpy(projection))
        head.background_mean.copy_(torch.from_numpy(z.mean(0)))
        head.background_variance.copy_(torch.from_numpy(z.var(0).clip(1e-4)))
        for label in (0, 1):
            group = (pools[label] - pca.mean_) @ projection
            mixture = GaussianMixture(args.components, covariance_type="diag", reg_covar=1e-3,
                                      n_init=1, random_state=args.seed, max_iter=100).fit(group)
            head.means[label].copy_(torch.from_numpy(mixture.means_))
            head.variances[label].copy_(torch.from_numpy(mixture.covariances_))
            head.weights[label].copy_(torch.from_numpy(mixture.weights_))
            print(f"Density class {label}: converged={mixture.converged_}", flush=True)
    return head


def summaries(head, documents, device):
    values = []
    with torch.no_grad():
        for doc in documents:
            evidence, coverage = head.summarize(doc["h"].to(device))
            values.append([float(evidence), float(coverage), float(doc["original_logit"]), doc["label"]])
    return torch.tensor(values, dtype=torch.float32, device=device)


def fit(args):
    if min(args.epochs, args.batch_size, args.micro_batch_size, args.nodes_per_doc, args.dim, args.components) < 1:
        raise ValueError("Training counts must be positive")
    if args.micro_batch_size > args.batch_size or args.lr <= 0:
        raise ValueError("Invalid micro batch or learning rate")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    pair = CheckpointPair.load(args.checkpoint_dir, args.seed, args.device, 1)
    ema_path = Path(pair.config["checkpoint_paths"][str(args.seed)])
    ema = torch.load(ema_path, map_location="cpu", weights_only=False)
    config = ema["args"]
    if (config["struct"] != 0 or config.get("gfeat", 0) != 0 or config["aug"] != "none" or config["readout"] != "pool3"
            or ema.get("weight_source") != "ema"
            or config.get("message_mode", "standard") != "standard"
            or config.get("contrast_mode", "none") != "none"):
        raise ValueError("Supply the current V4 baseline EMA checkpoint")
    backbone = torch.load(pair.a1, map_location="cpu", weights_only=True)
    if "format" in backbone:
        raise ValueError("Supply the original A1 checkpoint")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.dim > backbone["fc.weight"].shape[1]:
        raise ValueError("PCA dimension exceeds A1 representation dimension")
    if (args.output_dir / f"a1_seed{args.seed}.pt").exists():
        raise FileExistsError("Choose a new output directory for this run")
    from transformers import AutoConfig
    revision = AutoConfig.from_pretrained("roberta-base")._commit_hash
    signature = dict(a1_sha256=pair.a1_sha256, encoder_revision=revision,
                     environment=ev.environment(), code={n: ev.sha256(ev.REPO / n) for n in
                     ("v3_a1_fusion.py", "dep_vocab.json", "train_v4_a1_background.py")})
    scorer = AlignedScorer(pair.a1, args.device, revision=revision)
    sources = [ev.REPO / f"data/original_text/benchmarks/hc3/hc3_{split}.json" for split in ("train", "val")]
    cache = args.cache_dir / pair.a1_sha256
    train, val = [extract(scorer, scorer.graph, source, cache, signature) for source in sources]
    del scorer, ema
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    head = fit_densities(train, args).to(args.device)
    training, validation = [summaries(head, docs, args.device) for docs in (train, val)]
    del train, val
    optimizer = torch.optim.Adam(head.parameters(), lr=args.lr)
    best, history = float("inf"), []
    for epoch in range(args.epochs + 1):
        if epoch:
            order = torch.randperm(len(training), device=args.device)
            for start in range(0, len(order), args.batch_size):
                indexes = order[start:start + args.batch_size]
                optimizer.zero_grad(set_to_none=True)
                for chunk in indexes.split(args.micro_batch_size):
                    batch = training[chunk]
                    probability = head.probability(*batch[:, :3].T).clamp(1e-7, 1 - 1e-7)
                    loss = torch.nn.functional.binary_cross_entropy(probability, batch[:, 3], reduction="sum")
                    (loss / len(indexes)).backward()
                optimizer.step()
        with torch.no_grad():
            probability = head.probability(*validation[:, :3].T).clamp(1e-7, 1 - 1e-7)
            loss = torch.nn.functional.binary_cross_entropy(probability, validation[:, 3]).item()
        history.append(dict(epoch=epoch, clean_validation_bce=loss))
        if loss < best:
            best = loss
            save(args.output_dir / f"a1_seed{args.seed}.pt", dict(format="a1_background_v1", backbone=backbone,
                 config=head.config, readout={k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                 seed=args.seed, epoch=epoch, source_a1_sha256=pair.a1_sha256, signature=signature))
        print(f"Readout epoch {epoch}: clean validation BCE {loss:.6f}", flush=True)
    shutil.copyfile(ema_path, args.output_dir / f"v4_ema_seed{args.seed}.pt")
    shutil.copyfile(pair.a1, args.output_dir / f"a1_original_seed{args.seed}.pt")
    files = [args.output_dir / name for name in (f"a1_seed{args.seed}.pt", f"v4_ema_seed{args.seed}.pt")]
    ev.write_json(args.output_dir / "manifest.json", [dict(seed=args.seed, file=p.name, sha256=ev.sha256(p)) for p in files])
    ev.write_json(args.output_dir / "training.json", dict(arguments={k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
                  history=history, signature=signature, source_sha256={s.stem: source_digest(s) for s in sources},
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ev.REPO, text=True).strip()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--micro-batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--nodes-per-doc", type=int, default=32)
    p.add_argument("--dim", type=int, default=16)
    p.add_argument("--components", type=int, default=4)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=5.0)
    p.add_argument("--background-scale", type=float, default=2.0)
    p.add_argument("--mode", choices=("background", "no_background"), default="background")
    fit(p.parse_args())


if __name__ == "__main__":
    main()
