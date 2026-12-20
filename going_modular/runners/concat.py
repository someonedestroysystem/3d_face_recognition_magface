#!/usr/bin/env python3
"""Runner cho thực nghiệm concat 2 modality (thay cho notebook).

Cách dùng:
    python -m going_modular.runners.concat --config configs/photometric_db_new/concat_albedo_normal_iresnet18.yaml
"""

import json
from pathlib import Path

from .common import (
    build_arg_parser,
    json_default as _json_default,
    prepare,
    plan_gpus,
    resolve_path,
    resolve_pose_config,
    run_main,
    setup_training,
)


def _prepare(args):
    return prepare(args, "concat")


def _plan_gpus(prep):
    return plan_gpus(prep, "concat")


def _run_training(
    prep,
    rank=0,
    world_size=1,
    local_rank=0,
    local_batch_sizes=None,
):
    import torch
    from torch.optim import Adam
    from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

    from going_modular.dataloader.multitask import create_concatv2_multitask_dataloader
    from going_modular.loss.ConcatMultiTaskLoss import ConcatMultiTaskLoss
    from going_modular.model.ConcatMTLFaceRecognition import ConcatMTLFaceRecognitionV2
    from going_modular.model.MTLFaceRecognition import MTLFaceRecognition
    from going_modular.train_eval.concat_train import fit
    from going_modular.utils.ModelCheckPoint import ModelCheckpoint
    from going_modular.utils.MultiMetricEarlyStopping import MultiMetricEarlyStopping

    conf = dict(prep["conf"])
    cfg = prep["cfg"]
    run_dir = Path(prep["run_dir"])
    seed = int(prep["seed"])
    distributed = world_size > 1

    setup = setup_training(
        conf, cfg, seed, rank, world_size, local_rank, local_batch_sizes,
        create_concatv2_multitask_dataloader, "concat", sync_bn_auto=False,
    )
    device = setup["device"]
    train_dataloader = setup["train_dataloader"]
    val_dataloader = setup["val_dataloader"]
    test_dataloader = setup["test_dataloader"]
    train_eval_dataloader = setup["train_eval_dataloader"]
    sync_bn = setup["sync_bn"]

    state1 = torch.load(prep["checkpoint_1"], map_location="cpu", weights_only=True)["model_state_dict"]
    state2 = torch.load(prep["checkpoint_2"], map_location="cpu", weights_only=True)["model_state_dict"]
    backbone1 = MTLFaceRecognition(conf["backbone"], conf["num_classes"])
    backbone2 = MTLFaceRecognition(conf["backbone"], conf["num_classes"])
    backbone1.load_state_dict(
        {k.replace("module.", ""): v for k, v in state1.items()}, strict=False
    )
    backbone2.load_state_dict(
        {k.replace("module.", ""): v for k, v in state2.items()}, strict=False
    )
    pose_cfg = resolve_pose_config(conf)
    model = ConcatMTLFaceRecognitionV2(
        backbone1,
        backbone2,
        conf["num_classes"],
        pose_out_dim=pose_cfg["pose_out_dim"],
        pose_scale=pose_cfg["pose_scale"],
    )
    for p in model.mtl_backbone1.parameters():
        p.requires_grad = False
    for p in model.mtl_backbone2.parameters():
        p.requires_grad = False
    if distributed and sync_bn:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = model.to(device)

    criterion = ConcatMultiTaskLoss(str(Path(conf["dataset_dir"]) / "train_set.csv"), conf)
    optimizer = Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=float(conf["base_lr"])
    )
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=20, T_mult=1, eta_min=1e-6)
    model_checkpoint = ModelCheckpoint(
        output_dir=str(run_dir),
        save_freq=int(conf.get("save_freq", 5)),
        verbose=1,
    )
    early_stopping = MultiMetricEarlyStopping(
        monitor_keys=["cosine_auc"],
        patience=1500,
        mode="max",
        verbose=0,
        save_dir=str(run_dir),
        start_from_epoch=0,
    )
    start_epoch = 0
    if prep.get("resume"):
        start_epoch = model_checkpoint.load_checkpoint(
            model,
            optimizer,
            scheduler,
            checkpoint_path=prep.get("resume_checkpoint"),
            map_location="cpu",
        )
        if rank == 0:
            print(f"[concat] resume từ epoch {start_epoch}: {prep.get('resume_checkpoint')}")
    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=bool(conf.get("find_unused_parameters", False)),
        )
        torch.manual_seed(seed + rank)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + rank)

    print(f"[concat] env={prep['environment']} run_dir={run_dir} device={device} rank={rank}/{world_size}")
    final_results = fit(
        conf=conf,
        start_epoch=start_epoch,
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        test_dataloader=test_dataloader,
        train_eval_dataloader=train_eval_dataloader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        early_stopping=early_stopping,
        model_checkpoint=model_checkpoint,
        open_set_kwargs={"n_boot": 1000, "seed": seed},
    )
    if rank == 0 and final_results is not None:
        (run_dir / "final_metrics.json").write_text(
            json.dumps(final_results, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    run_main("concat", args, _run_training)


if __name__ == "__main__":
    main()
