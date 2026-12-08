"""Train or replay the pinned ConsFormer Sudoku experiment."""
import argparse
import fcntl
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from data_files import HERE, REFERENCE, digest, fetch, stage
sys.path.insert(0, str(HERE / "reference"))
import experiment as original


def network():
    return original.ConsFormer(input_size=9, embedding_size=128, hidden_size=128,
        num_heads=3, expand_size=128, output_size=9, drop_out=0.1, num_layers=7,
        vocab_size=9, subset_threshold=0.5, ape_dim=2, mixing_strategy="add",
        rpe="no", tau=0.1)


def cuda_retry(func, size, device, discard=None):
    """Retry a *whole* batch after OOM. No optimizer update occurs in func."""
    while True:
        cpu_rng = torch.get_rng_state()
        gpu_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        try:
            return func(size), size
        except torch.OutOfMemoryError:
            if device.type != "cuda" or size == 1:
                raise
        # Outside the except clause so the exception's traceback releases tensors.
        if discard:
            discard()
        gc.collect()
        torch.cuda.empty_cache()
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(gpu_rng, device)
        size = max(1, size//2)
        print(f"CUDA memory limit reached. Retrying with at most {size} puzzles at once.", flush=True)


def block_loss(model, objective, graph, x, mask, micro, training):
    n = len(x)
    total = 0.0
    for start in range(0, n, micro):
        clues = x[start:start+micro].to(graph.device)
        blank = mask[start:start+micro].to(graph.device)
        state = original.initialized(clues, blank)
        m = len(clues)
        adj = graph.expand(m, -1, -1)
        for _ in range(1 if training else 10):
            state, _ = model(state, adj, blank)
        # Upstream has a mean AND a final batch-size divisor.
        loss = objective(state) * (m / n)**2
        if training:
            loss.backward()
        total += loss.detach().item()
    if not math.isfinite(total):
        raise ArithmeticError("Nonfinite Sudoku loss")
    return total


def fit(model, task, graph, train, dev, folder, micro, epochs=5000, resume=False):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    best, best_epoch = math.inf, 0
    torch.manual_seed(1480)
    first_epoch = 1
    state_path = folder/"training-state.pt"
    if resume:
        saved = torch.load(state_path, map_location="cpu", weights_only=True)
        if saved["epochs"] != epochs or saved["device"] != graph.device.type:
            raise ValueError("Resume with the original training budget and device type")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        best, best_epoch = saved["best_loss"], saved["best_epoch"]
        original.save_atomic(saved["best_model"], folder/"best.pt")
        micro = min(micro, saved["micro"])
        first_epoch = saved["epoch"] + 1
        torch.set_rng_state(saved["cpu_rng"])
        if graph.is_cuda:
            torch.cuda.set_rng_state(saved["cuda_rng"], graph.device)
        del saved
        print(f"Restored optimizer and RNG at epoch {first_epoch-1}", flush=True)
    for epoch in range(first_epoch, epochs+1):
        model.train()
        for start in range(0, len(train[0]), 512):
            x, mask = [tensor[start:start+512] for tensor in train[:2]]
            opt.zero_grad(set_to_none=True)
            def backward(cap):
                return block_loss(model, task.loss_fn, graph, x, mask, cap, True)
            _, micro = cuda_retry(backward, micro, graph.device,
                                  lambda: opt.zero_grad(set_to_none=True))
            opt.step()
        if epoch % 10 == 0 or epoch == epochs:
            model.eval()
            values = []
            with torch.no_grad():
                for start in range(0, len(dev[0]), 512):
                    x, mask = [t[start:start+512] for t in dev[:2]]
                    value, micro = cuda_retry(lambda cap: block_loss(
                        model, task.loss_fn, graph, x, mask, cap, False), micro, graph.device)
                    values.append(value)
            val = sum(values)/len(values)
            if val < best:
                best, best_epoch = val, epoch
                original.save_atomic(model.state_dict(), folder/"best.pt")
            if epoch == 10 or epoch % 100 == 0 or epoch == epochs:
                original.save_atomic(dict(model=model.state_dict(), optimizer=opt.state_dict(),
                    epoch=epoch, epochs=epochs, micro=micro, device=graph.device.type,
                    best_loss=best, best_epoch=best_epoch,
                    best_model=torch.load(folder/"best.pt", map_location="cpu", weights_only=True),
                    cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(graph.device) if graph.is_cuda else None), state_path)
            print(f"Epoch {epoch}/{epochs}, ID loss {val:.8g}, selected epoch {best_epoch}, microbatch {micro}", flush=True)
    return best_epoch, micro


@torch.no_grad()
def score(model, task, graph, datasets, cap, steps=original.STEPS):
    """Emulate the four evaluator ranks serially, preserving rank order and RNG."""
    model.eval()
    totals = {s: {k: [0,0] for k in steps} for s in datasets}
    for rank in range(4):
        torch.manual_seed(2861+rank)
        for split, (x, mask, labels) in datasets.items():
            # The original DataLoader takes one CPU RNG draw per new iterator.
            loader = torch.utils.data.DataLoader(torch.arange(rank,len(x),4),
                                                 batch_size=250,shuffle=False)
            for idx in loader:
                def batch(limit):
                    counts = torch.zeros((len(steps),2),dtype=torch.long,device=graph.device)
                    for ids in idx.split(limit):
                        blank = mask[ids].to(graph.device)
                        state = original.initialized(x[ids].to(graph.device), blank)
                        adj = graph.expand(len(ids),-1,-1)
                        ever = torch.zeros(len(ids),dtype=torch.bool,device=graph.device)
                        for step in range(1,max(steps)+1):
                            state, _ = model(state, adj, blank)
                            valid = task.acc_fn.get_per_instance_accuracy(state)
                            ever |= valid
                            if step in steps:
                                row = steps.index(step)
                                counts[row,0] += ever.sum()
                                counts[row,1] += valid.sum()
                    return counts.tolist()
                rows, cap = cuda_retry(batch, cap, graph.device)
                for k,(a,b) in zip(steps, rows):
                    totals[split][k][0] += a
                    totals[split][k][1] += b
            print(f"Evaluation shard {rank+1}/4 finished {split}", flush=True)
    return {s: {str(k): dict(solved_by_step=a,solved_at_step=b,total=len(datasets[s][0]),
                              pct=100*a/len(datasets[s][0])) for k,(a,b) in rows.items()}
            for s,rows in totals.items()}, cap


def exact_train(cache, out):
    if torch.cuda.device_count()<4 or any("H100" not in torch.cuda.get_device_name(i) for i in range(4)):
        raise SystemExit("reference-train uses four H100s. Use train on smaller hardware.")
    (out/"data").symlink_to(cache,target_is_directory=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(HERE),str(HERE/"reference")]),
               SUDOKU_RUN_DIR=str(out),
               OMP_NUM_THREADS="1")
    subprocess.run([sys.executable,"-m","torch.distributed.run","--standalone","--nproc-per-node=4",
                    str(HERE/"reference/experiment.py"),"paper"],check=True,env=env)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", nargs="?", choices=["replay","train","reference-train"], default="replay")
    p.add_argument("--cache",type=Path,default=Path("cache"))
    output_args=p.add_mutually_exclusive_group()
    output_args.add_argument("--resume",type=Path,help="Resume portable training from this run directory")
    output_args.add_argument("--output",type=Path,help="New run directory (created automatically by default)")
    p.add_argument("--checkpoint",type=Path,help="Replay local weights, e.g. runs/.../best.pt")
    p.add_argument("--microbatch",type=int,default=128,help="Upper bound for portable training microbatch")
    p.add_argument("--eval-batch",type=int,default=250,help="Upper bound for puzzles per forward during evaluation")
    args=p.parse_args()
    if args.microbatch<1 or args.eval_batch<1 or (args.checkpoint and args.mode!="replay"):
        p.error("Batch limits must be positive; --checkpoint applies only to replay")
    if args.resume and args.mode!="train":
        p.error("--resume applies to portable training")
    cache=args.cache.resolve()
    if args.resume:
        out=args.resume.resolve()
        if not (out/"training-state.pt").is_file():
            p.error(f"No training-state.pt in {out}")
    elif args.output:
        out=args.output.resolve()
        out.mkdir(parents=True,exist_ok=False)
    else:
        Path("runs").mkdir(exist_ok=True)
        out=Path(tempfile.mkdtemp(prefix=args.mode+"-",dir="runs")).resolve()
    # Hold one writer for the entire run, including selection and evaluation.
    lock=(out/".run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    print(f"Saving to {out}",flush=True)
    stage(cache)
    if args.mode=="reference-train":
        return exact_train(cache,out)
    dev=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    task=original.SudokuTask(original.CustomSudokuLossMSE(),original.CustomSudokuAccuracy())
    graph=task.get_constraint_graph_adj_mat().to(dev)
    def load(split,n):
        # Original loader expects root/data. Keep all tensors in host RAM.
        (out/"data").mkdir(exist_ok=True)
        for prefix in ("sudoku","labels"):
            name=f"{prefix}_{split}.pt"
            link=out/"data"/name
            if link.is_symlink() and link.resolve()==(cache/name).resolve():
                continue
            link.symlink_to(cache/name)
        return original.load_data(out,split,n,torch.device("cpu"))
    datasets=dict(id=load("39_50_test",1000),ood=load("47_64_test",18000))
    torch.manual_seed(1479)
    model=network().to(dev)
    selected, micro = None, None
    if args.mode=="train":
        selected,micro=fit(model,task,graph,load("39_50_train",9000),datasets["id"],out,min(args.microbatch,512),resume=bool(args.resume))
        checkpoint=out/"best.pt"
    else:
        checkpoint=args.checkpoint or cache/"sudoku-paper-best.pt"
        if args.checkpoint is None:
            url=(HERE/"checkpoint_url.txt").read_text().strip()
            fetch(url,checkpoint,REFERENCE["checkpoint_sha256"],10721220)
    sha=digest(checkpoint)
    if sha==REFERENCE["checkpoint_sha256"]:
        selected=REFERENCE["selected_epoch"]
    model.load_state_dict(torch.load(checkpoint,map_location=dev,weights_only=True))
    results, eval_batch=score(model,task,graph,datasets,min(args.eval_batch,250))
    receipt=dict(mode=args.mode,torch=str(torch.__version__),cuda=torch.version.cuda,
                 device=torch.cuda.get_device_name(dev) if dev.type=="cuda" else "cpu",
                 checkpoint_sha256=sha,selected_epoch=selected,final_train_microbatch=micro,
                 final_eval_batch=eval_batch,train_seed=1479 if args.mode=="train" else None,
                 eval_seed_base=2861,results=results)
    original.atomic_json(out/"results.json",receipt)
    print(json.dumps({s:rows["2000"] for s,rows in results.items()},indent=2),flush=True)


if __name__=="__main__":
    main()
