from .common import fit as _fit, train_epoch

SINGLE_LOSS_NAMES = [
    "id",
    "gender",
    "da_gender",
    "emotion",
    "da_emotion",
    "pose",
    "da_pose",
    "facial_hair",
    "da_facial_hair",
    "spectacles",
    "da_spectacles",
]


def fit(
    conf: dict,
    start_epoch: int,
    model,
    train_dataloader,
    val_dataloader,
    test_dataloader,
    train_eval_dataloader,
    criterion,
    optimizer,
    scheduler,
    early_stopping=None,
    model_checkpoint=None,
    open_set_kwargs: dict = None,
):
    return _fit(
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
        open_set_kwargs=open_set_kwargs,
        loss_names=SINGLE_LOSS_NAMES,
    )
