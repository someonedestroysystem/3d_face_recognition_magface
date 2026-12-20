from __future__ import annotations

import math
import os
import random
import socket
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Sampler


@dataclass
class GPUInfo:
    index: int
    name: str
    total_memory_gb: float
    free_memory_gb: float | None
    sm_count: int
    major: int
    minor: int
    capability: str
    clock_rate_mhz: float = 0.0
    memory_bandwidth_gb_s: float = 0.0

    def to_dict(self):
        return asdict(self)


def _parse_device_ids(value):
    if value is None:
        return None
    if isinstance(value, str):
        parts = [p.strip() for p in value.split(",") if p.strip()]
        return [int(p) for p in parts]
    return [int(v) for v in value]


def list_gpus(device_ids=None, min_free_mem_gb=0.0):
    if not torch.cuda.is_available():
        return []
    count = torch.cuda.device_count()
    ids = _parse_device_ids(device_ids)
    if ids is None:
        ids = list(range(count))
    infos = []
    for idx in ids:
        if idx < 0 or idx >= count:
            continue
        props = torch.cuda.get_device_properties(idx)
        total = int(props.total_memory)
        free = total
        try:
            free, total = torch.cuda.mem_get_info(idx)
        except Exception:
            pass
        total_gb = total / (1024 ** 3)
        free_gb = free / (1024 ** 3)
        if min_free_mem_gb and free_gb < float(min_free_mem_gb):
            continue
        clock_khz = float(getattr(props, "clock_rate", 0.0) or 0.0)
        clock_mhz = clock_khz / 1000.0 if clock_khz > 1e5 else clock_khz
        mem_clock_khz = float(getattr(props, "memory_clock_rate", 0.0) or 0.0)
        bus_width = float(getattr(props, "memory_bus_width", 0.0) or 0.0)
        bw_gb_s = mem_clock_khz * 1000.0 * 2.0 * (bus_width / 8.0) / 1e9
        infos.append(
            GPUInfo(
                index=int(idx),
                name=str(props.name),
                total_memory_gb=round(total_gb, 3),
                free_memory_gb=round(free_gb, 3),
                sm_count=int(props.multi_processor_count),
                major=int(props.major),
                minor=int(props.minor),
                capability=f"sm_{props.major}{props.minor}",
                clock_rate_mhz=round(clock_mhz, 1),
                memory_bandwidth_gb_s=round(bw_gb_s, 1),
            )
        )
    return infos


def select_gpus(gpu_cfg=None, batch_size=None):
    gpu_cfg = gpu_cfg or {}
    device_ids = gpu_cfg.get("ids", gpu_cfg.get("devices"))
    infos = list_gpus(
        device_ids=device_ids,
        min_free_mem_gb=float(gpu_cfg.get("min_free_mem_gb", 0.0)),
    )
    max_gpus = gpu_cfg.get("max_gpus")
    if max_gpus is not None:
        infos = infos[: max(1, int(max_gpus))]
    if batch_size is not None:
        bs = int(batch_size)
        if bs > 0 and len(infos) > bs:
            infos = infos[:bs]
    return infos


def _benchmark_step_ms(info, warmup=1, iters=4, batch_size=32):
    torch.cuda.set_device(info.index)
    device = torch.device(f"cuda:{info.index}")
    layers = torch.nn.Sequential(
        torch.nn.Conv2d(3, 64, 3, stride=2, padding=1),
        torch.nn.BatchNorm2d(64),
        torch.nn.ReLU(inplace=True),
        torch.nn.Conv2d(64, 128, 3, stride=2, padding=1),
        torch.nn.BatchNorm2d(128),
        torch.nn.ReLU(inplace=True),
        torch.nn.Conv2d(128, 256, 3, stride=2, padding=1),
        torch.nn.BatchNorm2d(256),
        torch.nn.ReLU(inplace=True),
        torch.nn.Conv2d(256, 512, 3, stride=2, padding=1),
        torch.nn.BatchNorm2d(512),
        torch.nn.ReLU(inplace=True),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(512, 512),
    ).to(device)
    x = torch.randn(batch_size, 3, 112, 112, device=device)
    target = torch.randn(batch_size, 512, device=device)

    def step():
        out = layers(x)
        loss = torch.nn.functional.mse_loss(out, target)
        layers.zero_grad(set_to_none=True)
        loss.backward()

    for _ in range(warmup):
        step()
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        step()
    end.record()
    torch.cuda.synchronize(device)
    ms = start.elapsed_time(end) / max(1, iters)
    del layers, x, target
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    return max(ms, 1e-6)


def benchmark_weights(infos, warmup=1, iters=4):
    if not infos:
        return []
    weights = []
    for info in infos:
        try:
            ms = _benchmark_step_ms(info, warmup=warmup, iters=iters)
            weights.append(1.0 / ms)
        except Exception:
            fallback = float(max(1, info.sm_count)) * max(1.0, info.clock_rate_mhz or 1.0)
            weights.append(fallback)
    return weights


def theoretical_weights(infos):
    weights = []
    max_bw = max((g.memory_bandwidth_gb_s for g in infos), default=0.0) or 1.0
    for info in infos:
        clock = info.clock_rate_mhz if info.clock_rate_mhz > 0 else 1.0
        score = max(1, info.sm_count) * clock
        bw = info.memory_bandwidth_gb_s
        if bw > 0:
            score *= 1.0 + 0.15 * (bw / max_bw)
        weights.append(max(1.0, score))
    return weights


def compute_weights(infos, weight_by="auto"):
    if not infos:
        return []
    weight_by = (weight_by or "auto").lower()
    if weight_by == "sm":
        return [float(max(1, g.sm_count)) for g in infos]
    if weight_by == "memory":
        return [float(max(1e-6, g.total_memory_gb)) for g in infos]
    if weight_by == "equal":
        return [1.0 for _ in infos]
    if weight_by == "theoretical":
        return theoretical_weights(infos)
    if weight_by == "benchmark":
        return benchmark_weights(infos)
    if weight_by == "auto":
        try:
            weights = benchmark_weights(infos)
            if weights and all(w > 0 for w in weights):
                return weights
        except Exception:
            pass
        return theoretical_weights(infos)
    raise ValueError(f"weight_by không hỗ trợ: {weight_by}")


def plan_gpus(conf, cfg=None):
    gpu_cfg = dict(conf.get("gpu") or (cfg or {}).get("gpu") or {})
    strategy = str(gpu_cfg.get("strategy", conf.get("strategy", "auto"))).lower()
    if strategy not in ("auto", "single", "ddp"):
        raise ValueError(f"strategy không hỗ trợ: {strategy}")
    if not torch.cuda.is_available():
        return {
            "strategy": "single",
            "gpus": [],
            "weights": [],
            "batch_sizes": None,
            "weight_by": None,
            "gpu_cfg": gpu_cfg,
            "cpu": True,
        }
    batch_size = int(conf.get("batch_size", 64))
    infos = select_gpus(gpu_cfg, batch_size=batch_size)
    weight_by = str(gpu_cfg.get("weight_by", "auto")).lower()
    weights = compute_weights(infos, weight_by) if infos else []
    if strategy == "single" or len(infos) <= 1:
        return {
            "strategy": "single",
            "gpus": infos,
            "weights": weights,
            "batch_sizes": None,
            "weight_by": weight_by,
            "gpu_cfg": gpu_cfg,
            "cpu": False,
        }
    batch_sizes = partition_batch(batch_size, weights)
    return {
        "strategy": "ddp",
        "gpus": infos,
        "weights": weights,
        "batch_sizes": batch_sizes,
        "weight_by": weight_by,
        "gpu_cfg": gpu_cfg,
        "cpu": False,
    }


def partition_batch(global_batch_size, weights, min_per_rank=1):
    global_batch_size = int(global_batch_size)
    if not weights:
        raise ValueError("weights rỗng")
    n = len(weights)
    min_per_rank = max(1, int(min_per_rank))
    if global_batch_size < n * min_per_rank:
        raise ValueError(
            f"global batch {global_batch_size} < {n} GPU * min_per_rank {min_per_rank}"
        )
    total_w = float(sum(weights))
    if total_w <= 0:
        raise ValueError("tổng weights phải > 0")
    raw = [global_batch_size * float(w) / total_w for w in weights]
    parts = [max(min_per_rank, int(math.floor(x))) for x in raw]
    diff = global_batch_size - sum(parts)
    if diff > 0:
        order = sorted(
            range(n),
            key=lambda i: (raw[i] - math.floor(raw[i]), weights[i]),
            reverse=True,
        )
        k = 0
        while diff > 0:
            parts[order[k % n]] += 1
            diff -= 1
            k += 1
    elif diff < 0:
        order = sorted(range(n), key=lambda i: parts[i], reverse=True)
        k = 0
        while diff < 0:
            i = order[k % n]
            if parts[i] > min_per_rank:
                parts[i] -= 1
                diff += 1
            k += 1
            if k > n * global_batch_size:
                break
    if sum(parts) != global_batch_size:
        raise RuntimeError(f"Không chia được batch {global_batch_size} với weights={weights}")
    return parts


class SMWeightedDistributedSampler(Sampler):
    def __init__(
        self,
        dataset,
        weights=None,
        global_batch_size=None,
        local_batch_sizes=None,
        num_replicas=None,
        rank=0,
        shuffle=True,
        seed=42,
        drop_last=False,
    ):
        self.dataset = dataset
        self.num_samples = len(dataset)
        if local_batch_sizes is None:
            if weights is None or global_batch_size is None:
                raise ValueError("Cần weights + global_batch_size hoặc local_batch_sizes")
            local_batch_sizes = partition_batch(global_batch_size, weights)
        self.local_batch_sizes = [int(x) for x in local_batch_sizes]
        self.num_replicas = len(self.local_batch_sizes)
        if num_replicas is not None and int(num_replicas) != self.num_replicas:
            raise ValueError("num_replicas không khớp local_batch_sizes")
        self.rank = int(rank)
        if not (0 <= self.rank < self.num_replicas):
            raise ValueError(f"rank={self.rank} ngoài [0, {self.num_replicas})")
        computed_global = sum(self.local_batch_sizes)
        self.global_batch_size = computed_global if global_batch_size is None else int(global_batch_size)
        if self.global_batch_size != computed_global:
            raise ValueError("global_batch_size phải bằng tổng local_batch_sizes")
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    @property
    def local_batch_size(self):
        return self.local_batch_sizes[self.rank]

    @property
    def steps_per_epoch(self):
        if self.drop_last:
            return self.num_samples // self.global_batch_size
        return math.ceil(self.num_samples / self.global_batch_size)

    def __len__(self):
        return self.steps_per_epoch * self.local_batch_size

    def __iter__(self):
        steps = self.steps_per_epoch
        needed = steps * self.global_batch_size
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        if self.num_samples == 0:
            order = torch.empty(0, dtype=torch.long)
        elif self.shuffle:
            order = torch.randperm(self.num_samples, generator=g)
        else:
            order = torch.arange(self.num_samples)
        if needed > 0:
            if needed <= self.num_samples:
                order = order[:needed]
            else:
                reps = math.ceil(needed / self.num_samples)
                order = order.repeat(reps)[:needed]
        offset = sum(self.local_batch_sizes[: self.rank])
        n_local = self.local_batch_size
        indices = []
        for step in range(steps):
            start = step * self.global_batch_size + offset
            indices.extend(order[start : start + n_local].tolist())
        return iter(indices)


def loss_scale_for_rank(local_batch_sizes, rank):
    total = float(sum(local_batch_sizes))
    if total <= 0:
        raise ValueError("local_batch_sizes rỗng")
    return len(local_batch_sizes) * float(local_batch_sizes[int(rank)]) / total


def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def setup_distributed(
    rank,
    world_size,
    local_rank=None,
    backend=None,
    master_addr=None,
    master_port=None,
):
    if master_addr is not None:
        os.environ["MASTER_ADDR"] = str(master_addr)
    if master_port is not None:
        os.environ["MASTER_PORT"] = str(master_port)
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(find_free_port()))
    if backend is None:
        backend = "nccl" if torch.cuda.is_available() and dist.is_nccl_available() else "gloo"
    if not dist.is_initialized():
        dist.init_process_group(
            backend=backend,
            init_method="env://",
            rank=int(rank),
            world_size=int(world_size),
        )
    local_rank = int(rank if local_rank is None else local_rank)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return local_rank


def cleanup_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_distributed():
    return dist.is_available() and dist.is_initialized()


def get_rank():
    return dist.get_rank() if is_distributed() else 0


def get_world_size():
    return dist.get_world_size() if is_distributed() else 1


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def resolve_num_workers(config, world_size=None):
    if not config.get("auto_num_workers", False):
        return int(config.get("num_workers", 0) or 0)
    cpu = os.cpu_count() or 2
    w = int(world_size or get_world_size())
    return max(
        1,
        min(int(config.get("auto_num_workers_max", 8)), cpu // max(1, w) - 1),
    )


def broadcast_object(obj, src=0):
    if not is_distributed():
        return obj
    payload = [obj]
    device = None
    if dist.get_backend() == "nccl" and torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
    dist.broadcast_object_list(payload, src=int(src), device=device)
    return payload[0]


class ContiguousDistributedEvalSampler(Sampler):
    def __init__(self, dataset, num_replicas=None, rank=0):
        self.dataset = dataset
        self.num_samples = len(dataset)
        self.num_replicas = int(num_replicas or 1)
        self.rank = int(rank)
        if not (0 <= self.rank < self.num_replicas):
            raise ValueError(f"rank={self.rank} ngoài [0, {self.num_replicas})")
        base = self.num_samples // self.num_replicas
        rem = self.num_samples % self.num_replicas
        self.start = self.rank * base + min(self.rank, rem)
        self.length = base + (1 if self.rank < rem else 0)

    def __iter__(self):
        return iter(range(self.start, self.start + self.length))

    def __len__(self):
        return self.length


def shard_eval_dataloader(dataloader, rank, world_size):
    if dataloader is None or world_size <= 1:
        return dataloader
    dataset = dataloader.dataset
    sampler = ContiguousDistributedEvalSampler(
        dataset, num_replicas=world_size, rank=rank
    )
    num_workers = int(getattr(dataloader, "num_workers", 0) or 0)
    kwargs = {
        "dataset": dataset,
        "batch_size": getattr(dataloader, "batch_size", None),
        "sampler": sampler,
        "num_workers": num_workers,
        "collate_fn": getattr(dataloader, "collate_fn", None),
        "pin_memory": bool(getattr(dataloader, "pin_memory", False)),
        "drop_last": False,
    }
    if kwargs["batch_size"] is None:
        kwargs.pop("batch_size")
    if num_workers > 0:
        kwargs["persistent_workers"] = bool(getattr(dataloader, "persistent_workers", False))
        pf = getattr(dataloader, "prefetch_factor", None)
        if pf:
            kwargs["prefetch_factor"] = pf
    worker_init_fn = getattr(dataloader, "worker_init_fn", None)
    if worker_init_fn is not None:
        kwargs["worker_init_fn"] = worker_init_fn
    return DataLoader(**kwargs)


def all_gather_padded_tensor(tensor):
    if not is_distributed():
        return [tensor]
    world_size = get_world_size()
    backend = dist.get_backend()
    if tensor.device.type == "cpu" and torch.cuda.is_available() and backend == "nccl":
        device = torch.device("cuda", torch.cuda.current_device())
    else:
        device = tensor.device
    t = tensor.to(device)
    n = int(t.shape[0])
    meta = [None] * world_size
    dist.all_gather_object(meta, (n, list(t.shape[1:])))
    max_n = max((int(m[0]) for m in meta), default=0)
    trailing_len = len(t.shape) - 1
    tail = tuple(
        max((int(m[1][i]) for m in meta if len(m[1]) > i), default=0)
        for i in range(trailing_len)
    )
    padded = t.new_zeros((max_n,) + tail)
    if n > 0:
        padded[:n] = t
    gathered = [torch.empty_like(padded) for _ in range(world_size)]
    dist.all_gather(gathered, padded)
    return [gathered[r][: int(meta[r][0])] for r in range(world_size)]


def all_gather_objects(obj):
    if not is_distributed():
        return [obj]
    world_size = get_world_size()
    gathered = [None] * world_size
    dist.all_gather_object(gathered, obj)
    return gathered


def all_reduce_sum(values, device=None):
    values = [float(v) for v in values]
    if not is_distributed():
        return values
    if device is None:
        if torch.cuda.is_available() and dist.get_backend() == "nccl":
            device = torch.device("cuda", torch.cuda.current_device())
        else:
            device = torch.device("cpu")
    elif isinstance(device, str):
        device = torch.device(device)
    t = torch.tensor(values, dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return [float(x) for x in t.detach().cpu().tolist()]
