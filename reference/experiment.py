"""Sharded training with the pinned ConsFormer forward, loss and Sudoku checker."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from consformer.criterion import CustomSudokuAccuracy, CustomSudokuLossMSE
from consformer.csptask import SudokuTask
from consformer.solvers import ConsFormer
from consformer.trainer import Trainer
from outputs import atomic_json, now, report_metrics

STEPS = (1, 2, 5, 10, 50, 100, 200, 500, 1000, 2000)
SEED = 1479


def load_data(root, split, count, device):
    folder = root / "data"
    x, y = [torch.load(folder / f"{prefix}_{split}.pt", map_location="cpu", weights_only=True)
            .float().reshape(-1, 81, 9) for prefix in ("sudoku", "labels")]
    assert x.shape == y.shape == (count, 81, 9)
    assert ((x == 0) | (x == 1)).all() and ((y == 0) | (y == 1)).all()
    fixed = x.sum(-1)
    assert (fixed <= 1).all() and (x * y).sum() == fixed.sum() and (y.sum(-1) == 1).all()
    mask = fixed == 0
    return x.to(device), mask.to(device), y.to(device)


def initialized(x, mask):
    # The upstream trainer draws the random initial assignments on CPU.
    x = x.clone()
    rand = torch.rand(x[mask].shape)
    x[mask] = rand.softmax(dim=-1).to(x.device)
    return x


def save_atomic(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def eval_loss(model, objective, data, graph, rank, world):
    # Match the unweighted average of the two *batch* losses in Trainer.train.
    x, mask, _ = data
    losses = []
    with torch.no_grad():
        for start in range(0, len(x), 512):
            n = min(len(x) - start, 512)
            ix = slice(start + rank*n//world, start + (rank+1)*n//world)
            state = initialized(x[ix], mask[ix])
            adj = graph.expand(len(state), -1, -1)
            for _ in range(10):
                state, _ = model(state, adj, mask[ix])
            local = len(state)
            # Upstream divides its three means by batch size a second time.
            loss = objective(state) * (local / n)**2
            dist.all_reduce(loss)
            losses.append(loss.item())
    return sum(losses) / len(losses)


def evaluate(model, task, data, graph, rank, world, root, split, metrics):
    x, mask, labels = data
    # Each original batch of 1000 is split across ranks, with disjoint puzzle IDs.
    shard = slice(rank, len(x), world)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(
        x[shard], labels[shard], graph.expand(len(x[shard]), -1, -1), mask[shard]),
        batch_size=1000//world, shuffle=False)
    trainer = Trainer(model, task, graph.device, train_loader=None)
    totals = torch.zeros((len(STEPS), 2), device=graph.device, dtype=torch.long)
    offsets = 0
    for batch_idx, batch in enumerate(loader):
        # Run unmodified upstream evaluate_by_iters, instrumenting its checker
        # to also collect terminal-step validity on the exact same trajectories.
        check = task.acc_fn.get_per_instance_accuracy
        call = 0
        def observed(predictions):
            nonlocal call
            call += 1
            valid = check(predictions)
            if call in STEPS:
                totals[STEPS.index(call), 1] += valid.sum()
            return valid
        task.acc_fn.get_per_instance_accuracy = observed
        try:
            rates, _ = trainer.evaluate_by_iters([batch], split, list(STEPS))
        finally:
            task.acc_fn.get_per_instance_accuracy = check
        size = len(batch[0])
        assert call == max(STEPS)
        totals[:, 0] += totals.new_tensor([round(rates[s]*size) for s in STEPS])
        offsets += size
        if rank == 0:
            report_metrics(dict(metrics, eval_batches=batch_idx+1), stage=f"evaluate_{split}")
    assert offsets == len(x[shard])
    dist.all_reduce(totals)
    values = totals.tolist()
    assert all(0 <= end <= ever <= len(x) for ever, end in values)
    assert values == sorted(values, key=lambda v:v[0])
    return {str(s): dict(solved_by_step=a, solved_at_step=b, total=len(x),
                         pct=100*a/len(x)) for s,(a,b) in zip(STEPS,values)}


def main(arm):
    root = Path(os.environ["SUDOKU_RUN_DIR"])
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    assert world == 4
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl")
    torch.set_num_threads(1)
    probe = torch.randn(64, 64, device=device, requires_grad=True)
    (probe @ probe.T).square().mean().backward()
    assert torch.isfinite(probe.grad).all() and "H100" in torch.cuda.get_device_name(rank)
    task = SudokuTask(CustomSudokuLossMSE(), CustomSudokuAccuracy())
    graph = task.get_constraint_graph_adj_mat().to(device)
    train = load_data(root, "39_50_train", 9000, device)
    id_test = load_data(root, "39_50_test", 1000, device)
    hard = load_data(root, "47_64_test", 18000, device)
    for data in (train, id_test, hard):
        assert task.acc_fn.get_per_instance_accuracy(data[2][:128]).all()
    threshold, epochs = (0.5, 5000) if arm == "paper" else (0.7, 3000)
    torch.manual_seed(SEED)
    model = ConsFormer(input_size=9, embedding_size=128, hidden_size=128, num_heads=3,
                       expand_size=128, output_size=9, drop_out=0.1, num_layers=7,
                       vocab_size=9, subset_threshold=threshold, ape_dim=2,
                       mixing_strategy="add", rpe="no", tau=0.1).to(device)
    ddp = DistributedDataParallel(model, device_ids=[rank], static_graph=True,
                                  broadcast_buffers=False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    torch.manual_seed(SEED+rank+1)
    dist.barrier()
    start_epoch, best, selected = 1, math.inf, 0
    resume_path = root / "resume.pt"
    if resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        if rank == 0:
            save_atomic(saved["best_model"], root/"best.pt")
        dist.barrier()
        cpu_rng, cuda_rng = saved["rng"][rank]
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng, device)
        start_epoch, best, selected = saved["epoch"]+1, saved["best_loss"], saved["best_epoch"]
    metrics = dict(gpus=world, epochs_completed=start_epoch-1)
    if rank == 0:
        atomic_json(root / "runtime.json", dict(torch=torch.__version__, cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(rank), world=world, seed=SEED, epochs=epochs, threshold=threshold,
            batch_size=512, train_count=len(train[0]), id_count=len(id_test[0]), ood_count=len(hard[0]),
            missing_ranges={s: [int(m.sum(-1).min()),int(m.sum(-1).max())]
                for s,(_,m,_) in zip(("train","id","ood"),(train,id_test,hard))}))
    x, mask, _ = train
    for epoch in range(start_epoch, epochs+1):
        ddp.train()
        for start in range(0, len(x), 512):
            n = min(len(x)-start, 512)
            assert n % world == 0
            sl = slice(start+rank*n//world, start+(rank+1)*n//world)
            state = initialized(x[sl], mask[sl])
            pred, _ = ddp(state, graph.expand(len(state), -1, -1), mask[sl])
            # DDP averages gradients. Equal shards need local/global scaling
            # to retain the additional outer division in the upstream loss.
            loss = task.loss_fn(pred) * (len(state)/n)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % 10 == 0:
            model.eval()
            val = eval_loss(model, task.loss_fn, id_test, graph, rank, world)
            assert math.isfinite(val)
            if val < best:
                best, selected = val, epoch
                if rank == 0:
                    save_atomic(model.state_dict(), root/"best.pt")
            if epoch % 100 == 0 or epoch == 10:
                rng = [None]*world
                dist.all_gather_object(rng,(torch.get_rng_state(),torch.cuda.get_rng_state(device)))
                if rank == 0:
                    save_atomic(dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,
                                best_loss=best,best_epoch=selected,rng=rng,
                                best_model=torch.load(root/"best.pt", weights_only=True, map_location="cpu")),resume_path)
        if rank == 0 and (epoch == 1 or epoch % 10 == 0):
            train_loss = loss.detach().item()
            assert math.isfinite(train_loss)
            metrics.update(epochs_completed=epoch,optimizer_steps=18*epoch,rank0_last_batch_loss=train_loss)
            if selected:
                metrics.update(best_epoch=selected,best_id_loss=best)
            report_metrics(metrics,stage="train", step=epoch)
            with (root / "progress.jsonl").open("a") as out:
                print(json.dumps(dict(at=now(), **metrics)),file=out)
    dist.barrier()
    # Restore the selected model associated with the completed training budget.
    model.load_state_dict(torch.load(root/"best.pt",map_location=device,weights_only=True))
    torch.manual_seed(2861 + rank)
    results = {}
    for name, dataset in [("id", id_test), ("ood", hard)]:
        results[name] = evaluate(model,task,dataset,graph,rank,world,root,name,metrics)
        if rank == 0:
            metrics.update({f"{name}_evaluated":len(dataset[0]), f"{name}_pct_2000":results[name]["2000"]["pct"]})
            atomic_json(root/f"{name}.json",results[name])
    if rank == 0:
        atomic_json(root/"results.json",dict(arm=arm,selected_epoch=selected,train_seed=SEED,
            eval_seed_base=2861, checkpoint_sha256=hashlib.sha256((root/"best.pt").read_bytes()).hexdigest(), results=results))
        report_metrics(metrics, stage="complete")
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm",choices=["defaults","paper"])
    main(parser.parse_args().arm)
