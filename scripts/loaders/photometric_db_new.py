"""Dataset loader cho Photometric_DB_New.

Wrapper mỏng quanh going_modular.dataloader.multitask, không thay đổi logic
huấn luyện. Mỗi dataset khác có thể tự viết loader riêng với cùng convention:
    create_dataloaders(conf) -> {"train": ..., "test": ..., "probe": ..., "gallery": ...}
"""


def _build_transforms(conf):
    import albumentations as A
    from going_modular.utils.transforms import RandomResizedCropRect, GaussianNoise

    image_size = int(conf.get("image_size", 112))
    tf_cfg = conf.get("train_transform", {}) or {}
    train_transform = A.Compose(
        [
            RandomResizedCropRect(image_size),
            GaussianNoise(p=float(tf_cfg.get("gaussian_noise_p", 0.2))),
            A.HorizontalFlip(p=float(tf_cfg.get("horizontal_flip_p", 0.5))),
        ],
        additional_targets={
            "albedo": "image",
            "depthmap": "image",
            "normal": "image",
        },
    )
    test_transform = A.Compose(
        [A.Resize(image_size, image_size)],
        additional_targets={
            "albedo": "image",
            "depthmap": "image",
            "normal": "image",
        },
    )
    return train_transform, test_transform


def create_dataloaders(conf):
    from going_modular.dataloader.multitask import (
        create_multitask_dataloader,
        create_probe_gallery_dataloaders,
    )

    train_transform, test_transform = _build_transforms(conf)
    train_dl, test_dl = create_multitask_dataloader(
        conf, train_transform, test_transform
    )
    probe_dl, gallery_dl = create_probe_gallery_dataloaders(conf, test_transform)
    return {
        "train": train_dl,
        "test": test_dl,
        "probe": probe_dl,
        "gallery": gallery_dl,
    }
