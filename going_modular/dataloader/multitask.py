import torch
from torch.utils.data import Dataset, DataLoader, Sampler

import cv2, os, math
from pathlib import Path
from typing import Tuple
import random
import pandas as pd
import numpy as np
import OpenEXR
import Imath

from ..utils.gpu import resolve_num_workers, seed_worker

# Đặt seed toàn cục
seed = 42
torch.manual_seed(seed)
random.seed(seed)

# Dataset có 3 split: train, val, test.
# probe/gallery là 2 subset của test (cột `subset`), dùng cho đánh giá open-set.
VALID_SPLITS = ['train', 'val', 'test']
POSE_ANGLE_COLUMNS = ("Pose_Yaw", "Pose_Pitch", "Pose_Roll")
POSE_MODES = ("classification", "regression")


def _normalize_pose_mode(pose_mode):
    mode = str(pose_mode or "classification").lower()
    if mode not in POSE_MODES:
        raise ValueError(f"pose_mode phải thuộc {POSE_MODES}, nhận được: {pose_mode}")
    return mode


def _require_pose_columns(df):
    missing = [col for col in POSE_ANGLE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột pose 6DRepNet trong metadata: {missing}")


def _read_pose_angles(row, has_pose_angles):
    if not has_pose_angles:
        return 0.0, 0.0, 0.0
    return (
        float(row["Pose_Yaw"]),
        float(row["Pose_Pitch"]),
        float(row["Pose_Roll"]),
    )


def resolve_metadata_path(dataset_dir, split):
    if split not in VALID_SPLITS:
        raise ValueError(f"split phải thuộc {VALID_SPLITS}, nhận được: {split}")
    return Path(dataset_dir) / f"{split}_set.csv"


class LoadImage:
    @staticmethod
    def load_exr(filepath):
        exr_file = OpenEXR.InputFile(str(filepath))
        header = exr_file.header()
        dw = header["dataWindow"]
        width = dw.max.x - dw.min.x + 1
        height = dw.max.y - dw.min.y + 1
        channel_names = list(header["channels"].keys())
        pixel_type = Imath.PixelType(Imath.PixelType.FLOAT)

        if len(channel_names) == 1:
            data = exr_file.channel(channel_names[0], pixel_type)
            return np.frombuffer(data, dtype=np.float32).reshape(height, width)

        channels = []
        for name in ["R", "G", "B"]:
            if name in channel_names:
                data = exr_file.channel(name, pixel_type)
                channels.append(np.frombuffer(data, dtype=np.float32).reshape(height, width))
        return np.stack(channels, axis=-1)

    @staticmethod
    def load_exr_rgb(filepath):
        image = LoadImage.load_exr(filepath)
        if image.ndim == 2:  # EXR Y channel: expand gray into 3 identical RGB channels
            image = np.repeat(image[:, :, None], 3, axis=-1)
        elif image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"EXR shape không hỗ trợ: {image.shape}, path={filepath}")
        return image  # Already float32 and RGB (R, G, B); do not BGR2RGB or scale again


class CustomPhotometricDataset(Dataset):
    
    def __init__(
        self,
        dataset_dir: str,
        split: str,
        transform,
        data_type: str = 'normalmap',
        pose_mode: str = 'classification',
    ):
        '''
            split = ['train', 'val', 'test']
            data_type = ['normalmap', 'depthmap', 'albedo']
            pose_mode = ['classification', 'regression']
        '''
        self.dataset_dir = Path(dataset_dir)
        self.transform = transform
        self.data_type = data_type.lower()
        self.pose_mode = _normalize_pose_mode(pose_mode)
        
        # 1. Xác định file CSV dựa vào tham số train
        self.metadata_path = resolve_metadata_path(self.dataset_dir, split)
        
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file metadata tại: {self.metadata_path}")
            
        # Đọc file CSV MỘT LẦN DUY NHẤT và lưu vào self.df
        self.df = pd.read_csv(self.metadata_path)
        if self.pose_mode == "regression":
            _require_pose_columns(self.df)
        self.has_pose_angles = all(col in self.df.columns for col in POSE_ANGLE_COLUMNS)
        
        # 2. Ánh xạ type sang tên file ảnh mới
        filename_mapping = {
            'normalmap': 'normalmap_crop.exr',
            'depthmap': 'depthmap_crop.exr',
            'albedo': 'albedo_crop.exr'
        }
        
        if self.data_type not in filename_mapping:
            raise ValueError(f"Sai trường type: {data_type}")
            
        target_filename = filename_mapping[self.data_type]
        
        # 3. Tạo danh sách self.paths từ file CSV
        # Cấu trúc: dataset_dir / id / session / filename
        self.paths = []
        for _, row in self.df.iterrows():
            img_path = self.dataset_dir / str(row['id']) / str(row['session']) / target_filename
            self.paths.append(img_path)
            
        # 4. Lấy danh sách classes từ cột 'id' trong CSV
        self.classes = sorted(self.df['id'].astype(str).unique().tolist())

    def __len__(self):
        return len(self.paths)
    
    # Nhận vào index mà dataloader muốn lấy
    def __getitem__(self, index:int) -> Tuple[torch.Tensor, int]:
        image_path = self.paths[index]

        numpy_image = LoadImage.load_exr_rgb(image_path)
        
        gender, spectacles, facial_hair, pose, emotion = self.__extract_csv(index)
        yaw, pitch, roll = _read_pose_angles(self.df.iloc[index], self.has_pose_angles)
        label = image_path.parent.parent.name
        label_index = self.classes.index(label)
        
        if self.transform:
            numpy_image = self.transform(image = numpy_image)['image']
        
        # Đổi tử HWC sang CHW cho torch
        X = torch.from_numpy(numpy_image).permute(2,0,1)
        y = torch.tensor(
            [label_index, gender, spectacles, facial_hair, pose, emotion, yaw, pitch, roll],
            dtype=torch.float32,
        )
        return X, y
        
    def __extract_csv(self, index: int):
        row = self.df.iloc[index]
        return row["Gender"], row["Spectacles"], row["Facial_Hair"], row["Pose"], row["Emotion"]


class ConcatCustomPhotometricDatasetV3(Dataset):
    
    def __init__(self, dataset_dir:str, split:str, transform, pose_mode: str = 'classification'):
        self.dataset_dir = Path(dataset_dir)
        
        self.metadata_path = resolve_metadata_path(self.dataset_dir, split)
        
        # Đọc file CSV MỘT LẦN DUY NHẤT và lưu vào self.df
        self.df = pd.read_csv(self.metadata_path)
        self.pose_mode = _normalize_pose_mode(pose_mode)
        if self.pose_mode == "regression":
            _require_pose_columns(self.df)
        self.has_pose_angles = all(col in self.df.columns for col in POSE_ANGLE_COLUMNS)
        
        self.transform = transform
        
        # 2. Ánh xạ type sang tên file ảnh mới
        filename_mapping = {
            'albedo': 'albedo_crop.exr',
            'normalmap': 'normalmap_crop.exr',
            'depthmap': 'depthmap_crop.exr',
        }
        
        target_filename_1 = filename_mapping['albedo']
        target_filename_2 = filename_mapping['normalmap']
        target_filename_3 = filename_mapping['depthmap']
        
        # 3. Lấy danh sách classes từ cột 'id' trong CSV
        self.classes = sorted(self.df['id'].astype(str).unique().tolist())
        self.class_to_idx = {
            class_id: i
            for i, class_id in enumerate(self.classes)
        }
        
        # 4. Tạo danh sách self.paths từ file CSV
        self.data = []
        
        for _, row in self.df.iterrows():
            subject_id = str(row['id'])
            session = str(row['session'])
            img_path_1 = self.dataset_dir / subject_id / session / target_filename_1
            img_path_2 = self.dataset_dir / subject_id / session / target_filename_2
            img_path_3 = self.dataset_dir / subject_id / session / target_filename_3
            
            class_index = self.class_to_idx[subject_id]
            
            self.data.append((img_path_1, img_path_2, img_path_3, class_index))
    
        # 5. Kiểm tra file
        missing_files = [
            str(p)
            for item in self.data
            for p in item[:3]
            if not p.is_file()
        ]

        if missing_files:
            raise FileNotFoundError(
                f"Thiếu {len(missing_files)} file ảnh. "
                f"Ví dụ: {missing_files[:6]}"
            )
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, index:int) -> Tuple[torch.Tensor, int]:
        albedo_path, normal_path, depth_path, label_index = self.data[index]
        numpy_normal = LoadImage.load_exr_rgb(normal_path)
        numpy_albedo = LoadImage.load_exr_rgb(albedo_path)
        numpy_depth = LoadImage.load_exr_rgb(depth_path)
        
        row = self.df.iloc[index]
        
        gender = int(row['Gender'])
        spectacles = int(row['Spectacles'])
        facial_hair = int(row['Facial_Hair'])
        pose = int(row['Pose'])
        emotion = int(row['Emotion'])
        yaw, pitch, roll = _read_pose_angles(row, self.has_pose_angles)
        
        if self.transform:
            transformed = self.transform(image=numpy_normal, albedo=numpy_albedo, depthmap=numpy_depth)
            numpy_normal = transformed['image']
            numpy_albedo = transformed['albedo']
            numpy_depth = transformed['depthmap']
        
        # Stack các tensor lại thành một tensor duy nhất
        X = torch.stack((
            torch.from_numpy(numpy_normal).permute(2, 0, 1),
            torch.from_numpy(numpy_albedo).permute(2, 0, 1), 
            torch.from_numpy(numpy_depth).permute(2, 0, 1)
        ), dim=0)
        y = torch.tensor(
            [label_index, gender, spectacles, facial_hair, pose, emotion, yaw, pitch, roll],
            dtype=torch.float32,
        )
        return X, y
        

class ConcatCustomPhotometricDatasetV2(Dataset):
    
    def __init__(
        self,
        dataset_dir:str,
        split:str,
        data_type_1:str,
        data_type_2:str,
        transform,
        pose_mode: str = 'classification',
    ):
        self.dataset_dir = Path(dataset_dir)
        self.transform = transform
        self.data_type_1 = data_type_1.lower()
        self.data_type_2 = data_type_2.lower()
        self.pose_mode = _normalize_pose_mode(pose_mode)
        
        # 1. Xác định file CSV dựa vào tham số train
        self.metadata_path = resolve_metadata_path(self.dataset_dir, split)
        
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file metadata tại: {self.metadata_path}")
            
        # Đọc file CSV MỘT LẦN DUY NHẤT và lưu vào self.df
        self.df = pd.read_csv(self.metadata_path)
        if self.pose_mode == "regression":
            _require_pose_columns(self.df)
        self.has_pose_angles = all(col in self.df.columns for col in POSE_ANGLE_COLUMNS)
        
        # 2. Ánh xạ type sang tên file ảnh mới
        filename_mapping = {
            'normalmap': 'normalmap_crop.exr',
            'depthmap': 'depthmap_crop.exr',
            'albedo': 'albedo_crop.exr'
        }
        
        if self.data_type_1 not in filename_mapping:
            raise ValueError(f"Sai type_1: {data_type_1}")

        if self.data_type_2 not in filename_mapping:
            raise ValueError(f"Sai type_2: {data_type_2}")
            
        target_filename_1 = filename_mapping[self.data_type_1]
        target_filename_2 = filename_mapping[self.data_type_2]
        
        # 3. Lấy danh sách classes từ cột 'id' trong CSV
        self.classes = sorted(self.df['id'].astype(str).unique().tolist())
        self.class_to_idx = {
            class_id: i
            for i, class_id in enumerate(self.classes)
        }
        
        # 4. Tạo danh sách self.paths từ file CSV
        self.data = []
        
        for _, row in self.df.iterrows():
            subject_id = str(row['id'])
            session = str(row['session'])
            img_path_1 = self.dataset_dir / subject_id / session / target_filename_1
            img_path_2 = self.dataset_dir / subject_id / session / target_filename_2
            
            class_index = self.class_to_idx[subject_id]
            
            self.data.append((img_path_1, img_path_2, class_index))
   
        # 5. Kiểm tra file
        missing_files = [
            str(p)
            for item in self.data
            for p in item[:2]
            if not p.is_file()
        ]

        if missing_files:
            raise FileNotFoundError(
                f"Thiếu {len(missing_files)} file ảnh. "
                f"Ví dụ: {missing_files[:5]}"
            )
            
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, index:int) -> Tuple[torch.Tensor, int]:
        type1_path, type2_path, label_index = self.data[index]
        numpy_type1 = LoadImage.load_exr_rgb(type1_path)
        numpy_type2 = LoadImage.load_exr_rgb(type2_path)
        
        row = self.df.iloc[index]

        gender = int(row['Gender'])
        spectacles = int(row['Spectacles'])
        facial_hair = int(row['Facial_Hair'])
        pose = int(row['Pose'])
        emotion = int(row['Emotion'])
        yaw, pitch, roll = _read_pose_angles(row, self.has_pose_angles)
        
        if self.transform:
            transformed = self.transform(image=numpy_type1, image2=numpy_type2)
            numpy_type1 = transformed['image']
            numpy_type2 = transformed['image2']
        
        # Stack các tensor lại thành một tensor duy nhất
        X = torch.stack((
            torch.from_numpy(numpy_type1).permute(2, 0, 1),
            torch.from_numpy(numpy_type2).permute(2, 0, 1), 
        ), dim=0)
        y = torch.tensor(
            [label_index, gender, spectacles, facial_hair, pose, emotion, yaw, pitch, roll],
            dtype=torch.float32,
        )
        return X, y
        

class UniqueIdBatchSampler(Sampler):
    def __init__(self, labels, batch_size):
        self.labels = np.array(labels)
        self.batch_size = batch_size
        self.unique_labels = list(set(labels))
        self.label_indices = {l: [] for l in self.unique_labels}
        for idx, l in enumerate(self.labels): self.label_indices[l].append(idx)
    def __iter__(self):
        n_batches = len(self.labels) // self.batch_size
        for _ in range(n_batches):
            batch_labels = np.random.choice(self.unique_labels, size=self.batch_size, replace=False)
            batch_indices = [np.random.choice(self.label_indices[l]) for l in batch_labels]
            yield batch_indices
    def __len__(self): return len(self.labels) // self.batch_size


class DistributedUniqueIdBatchSampler(Sampler):
    def __init__(
        self,
        labels,
        local_batch_sizes,
        rank=0,
        seed=42,
        drop_last=False,
    ):
        self.labels = np.asarray(labels)
        self.unique_labels = sorted(set(int(x) for x in self.labels))
        self.label_indices = {l: [] for l in self.unique_labels}
        for idx, lab in enumerate(self.labels):
            self.label_indices[int(lab)].append(idx)
        self.local_batch_sizes = [int(x) for x in local_batch_sizes]
        self.num_replicas = len(self.local_batch_sizes)
        self.rank = int(rank)
        if not (0 <= self.rank < self.num_replicas):
            raise ValueError(f"rank={self.rank} ngoài [0, {self.num_replicas})")
        self.global_batch_size = sum(self.local_batch_sizes)
        if self.global_batch_size > len(self.unique_labels):
            raise ValueError(
                f"global batch {self.global_batch_size} > số identity {len(self.unique_labels)}"
            )
        if self.global_batch_size > len(self.labels):
            raise ValueError(
                f"global batch {self.global_batch_size} > số mẫu {len(self.labels)}"
            )
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    @property
    def steps_per_epoch(self):
        if self.drop_last:
            steps = len(self.labels) // self.global_batch_size
        else:
            steps = math.ceil(len(self.labels) / self.global_batch_size)
        return max(1, steps)

    @property
    def local_batch_size(self):
        return self.local_batch_sizes[self.rank]

    def __len__(self):
        return self.steps_per_epoch

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        offset = sum(self.local_batch_sizes[: self.rank])
        n_local = self.local_batch_size
        steps = self.steps_per_epoch
        for _ in range(steps):
            perm = torch.randperm(len(self.unique_labels), generator=g)[
                : self.global_batch_size
            ].tolist()
            chosen = [self.unique_labels[i] for i in perm]
            indices = []
            for lab in chosen:
                arr = self.label_indices[lab]
                j = int(torch.randint(0, len(arr), (1,), generator=g).item())
                indices.append(arr[j])
            yield indices[offset : offset + n_local]


def get_train_labels(dataset):
    if hasattr(dataset, "data"):
        return [int(item[-1]) for item in dataset.data]
    df = dataset.df
    unique_ids = sorted(df["id"].astype(str).unique().tolist())
    id_to_label = {v: i for i, v in enumerate(unique_ids)}
    return [id_to_label[str(v)] for v in df["id"]]


def build_dataloader(
    dataset,
    config,
    *,
    batch_size=None,
    shuffle=False,
    sampler=None,
    batch_sampler=None,
    training=False,
    drop_last=False,
    rank=None,
):
    num_workers = resolve_num_workers(config)
    use_cuda = torch.cuda.is_available()
    pin_memory = bool(config.get("pin_memory", use_cuda))
    kwargs = {
        "dataset": dataset,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "drop_last": bool(drop_last),
    }
    if batch_sampler is not None:
        kwargs["batch_sampler"] = batch_sampler
    else:
        kwargs["batch_size"] = batch_size
        if sampler is not None:
            kwargs["sampler"] = sampler
        else:
            kwargs["shuffle"] = bool(shuffle)
            if shuffle:
                seed = int(config.get("seed", 42))
                gen = torch.Generator()
                gen.manual_seed(seed + (0 if rank is None else int(rank)))
                kwargs["generator"] = gen
    if num_workers > 0:
        kwargs["worker_init_fn"] = seed_worker
        kwargs["persistent_workers"] = bool(config.get("persistent_workers", True))
        kwargs["prefetch_factor"] = int(config.get("prefetch_factor", 4))
    return DataLoader(**kwargs)


def _create_train_loader(train_data, config):
    if config.get("use_sampler", False):
        print(">>> SingleLoader: MODE = PK SAMPLER")
        labels = get_train_labels(train_data)
        return build_dataloader(
            train_data,
            config,
            batch_sampler=UniqueIdBatchSampler(labels, batch_size=config["batch_size"]),
            training=True,
        )
    return build_dataloader(
        train_data,
        config,
        batch_size=config["batch_size"],
        shuffle=True,
        training=True,
    )


def _create_dataloaders(config, train_transform, eval_transform, make_dataset):
    train_data = make_dataset("train", train_transform)
    val_data = make_dataset("val", eval_transform)
    test_data = make_dataset("test", eval_transform)
    train_dataloader = _create_train_loader(train_data, config)
    eval_batch_size = int(config.get("eval_batch_size", 64))
    val_dataloader = build_dataloader(
        val_data, config, batch_size=eval_batch_size, shuffle=False
    )
    test_dataloader = build_dataloader(
        test_data, config, batch_size=eval_batch_size, shuffle=False
    )
    return train_dataloader, val_dataloader, test_dataloader


def create_multitask_dataloader(
    config, train_transform, test_transform
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    pose_mode = config.get("pose_mode", "classification")

    def make_dataset(split, transform):
        return CustomPhotometricDataset(
            config["dataset_dir"], split, transform, config["type"],
            pose_mode=pose_mode,
        )

    return _create_dataloaders(config, train_transform, test_transform, make_dataset)


def create_concatv2_multitask_dataloader(
    config, train_transform, test_transform
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    pose_mode = config.get("pose_mode", "classification")

    def make_dataset(split, transform):
        return ConcatCustomPhotometricDatasetV2(
            config["dataset_dir"],
            split,
            config["type_1"],
            config["type_2"],
            transform,
            pose_mode=pose_mode,
        )

    return _create_dataloaders(config, train_transform, test_transform, make_dataset)


def create_concatv3_multitask_dataloader(
    config, train_transform, test_transform
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    pose_mode = config.get("pose_mode", "classification")

    def make_dataset(split, transform):
        return ConcatCustomPhotometricDatasetV3(
            config["dataset_dir"], split, transform, pose_mode=pose_mode
        )

    return _create_dataloaders(config, train_transform, test_transform, make_dataset)
