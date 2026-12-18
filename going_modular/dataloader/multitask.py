import torch
from torch.utils.data import Dataset, DataLoader, Sampler

import cv2, os
from pathlib import Path
from typing import Tuple
import random
import pandas as pd
import numpy as np
import OpenEXR
import Imath

# Đặt seed toàn cục
seed = 42
torch.manual_seed(seed)
random.seed(seed)

# Dataset chỉ có 2 split chính: train và test.
# probe/gallery là 2 subset của test, dùng cho đánh giá open-set.
VALID_SPLITS = ['train', 'val', 'test', 'probe', 'gallery']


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
    
    def __init__(self, dataset_dir: str, split: str, transform, data_type: str = 'normalmap'):
        '''
            split = ['train', 'test', 'probe', 'gallery']
            data_type = ['normalmap', 'depthmap', 'albedo']
        '''
        self.dataset_dir = Path(dataset_dir)
        self.transform = transform
        self.data_type = data_type.lower()
        
        # 1. Xác định file CSV dựa vào tham số train
        self.metadata_path = resolve_metadata_path(self.dataset_dir, split)
        
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file metadata tại: {self.metadata_path}")
            
        # Đọc file CSV MỘT LẦN DUY NHẤT và lưu vào self.df
        self.df = pd.read_csv(self.metadata_path)
        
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
        label = image_path.parent.parent.name
        label_index = self.classes.index(label)
        
        if self.transform:
            numpy_image = self.transform(image = numpy_image)['image']
        
        # Đổi tử HWC sang CHW cho torch
        X = torch.from_numpy(numpy_image).permute(2,0,1)
        y = torch.tensor([label_index, gender, spectacles, facial_hair, pose, emotion], dtype=torch.int)
        return X, y
        
    def __extract_csv(self, index: int):
        row = self.df.iloc[index]
        return row["Gender"], row["Spectacles"], row["Facial_Hair"], row["Pose"], row["Emotion"]


class ConcatCustomPhotometricDatasetV3(Dataset):
    
    def __init__(self, dataset_dir:str, split:str, transform):
        self.dataset_dir = Path(dataset_dir)
        
        self.metadata_path = resolve_metadata_path(self.dataset_dir, split)
        
        # Đọc file CSV MỘT LẦN DUY NHẤT và lưu vào self.df
        self.df = pd.read_csv(self.metadata_path)
        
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
        y = torch.tensor([label_index, gender, spectacles, facial_hair, pose, emotion], dtype=torch.int)
        return X, y
        

class ConcatCustomPhotometricDatasetV2(Dataset):
    
    def __init__(self, dataset_dir:str, split:str, data_type_1:str, data_type_2:str, transform):
        self.dataset_dir = Path(dataset_dir)
        self.transform = transform
        self.data_type_1 = data_type_1.lower()
        self.data_type_2 = data_type_2.lower()
        
        # 1. Xác định file CSV dựa vào tham số train
        self.metadata_path = resolve_metadata_path(self.dataset_dir, split)
        
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file metadata tại: {self.metadata_path}")
            
        # Đọc file CSV MỘT LẦN DUY NHẤT và lưu vào self.df
        self.df = pd.read_csv(self.metadata_path)
        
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
        
        if self.transform:
            transformed = self.transform(image=numpy_type1, image2=numpy_type2)
            numpy_type1 = transformed['image']
            numpy_type2 = transformed['image2']
        
        # Stack các tensor lại thành một tensor duy nhất
        X = torch.stack((
            torch.from_numpy(numpy_type1).permute(2, 0, 1),
            torch.from_numpy(numpy_type2).permute(2, 0, 1), 
        ), dim=0)
        y = torch.tensor([label_index, gender, spectacles, facial_hair, pose, emotion], dtype=torch.int)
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


def create_multitask_dataloader(config, train_transform, test_transform) -> Tuple[DataLoader, DataLoader]:
    train_data = CustomPhotometricDataset(config['dataset_dir'], 'train', train_transform, config['type'])
    test_data = CustomPhotometricDataset(config['dataset_dir'], 'test', test_transform, config['type'])

    use_sampler = config.get('use_sampler', False)

    if use_sampler:
        print(">>> SingleLoader: MODE = PK SAMPLER")
        df = pd.read_csv(resolve_metadata_path(config['dataset_dir'], 'train'))
        unique_ids = sorted(df['id'].unique())
        id_to_label = {id_val: i for i, id_val in enumerate(unique_ids)}
        labels_list = [id_to_label[row['id']] for _, row in df.iterrows()]
        train_dataloader = DataLoader(
            train_data,
            batch_sampler=UniqueIdBatchSampler(labels_list, batch_size=config['batch_size']),
            num_workers=config['num_workers'],
        )
    else:
        train_dataloader = DataLoader(
            train_data,
            batch_size=config['batch_size'],
            shuffle=True,
            num_workers=config['num_workers'],
        )

    test_dataloader = DataLoader(
        test_data,
        batch_size=64,
        shuffle=False,
        num_workers=config['num_workers'],
    )

    return train_dataloader, test_dataloader


def create_concatv2_multitask_dataloader(config, train_transform, test_transform) -> Tuple[DataLoader, DataLoader]:
    train_data = ConcatCustomPhotometricDatasetV2(
        config['dataset_dir'], 'train',
        config['type_1'], config['type_2'], train_transform,
    )
    test_data = ConcatCustomPhotometricDatasetV2(
        config['dataset_dir'], 'test',
        config['type_1'], config['type_2'], test_transform,
    )

    use_sampler = config.get('use_sampler', False)

    if use_sampler:
        print(">>> SingleLoader: MODE = PK SAMPLER")
        df = pd.read_csv(resolve_metadata_path(config['dataset_dir'], 'train'))
        unique_ids = sorted(df['id'].unique())
        id_to_label = {id_val: i for i, id_val in enumerate(unique_ids)}
        labels_list = [id_to_label[row['id']] for _, row in df.iterrows()]
        train_dataloader = DataLoader(
            train_data,
            batch_sampler=UniqueIdBatchSampler(labels_list, batch_size=config['batch_size']),
            num_workers=config['num_workers'],
        )
    else:
        train_dataloader = DataLoader(
            train_data,
            batch_size=config['batch_size'],
            shuffle=True,
            num_workers=config['num_workers'],
        )

    test_dataloader = DataLoader(
        test_data,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
    )
    return train_dataloader, test_dataloader


def create_concatv3_multitask_dataloader(config, train_transform, test_transform) -> Tuple[DataLoader, DataLoader]:
    train_data = ConcatCustomPhotometricDatasetV3(config['dataset_dir'], 'train', train_transform)
    test_data = ConcatCustomPhotometricDatasetV3(config['dataset_dir'], 'test', test_transform)

    use_sampler = config.get('use_sampler', False)

    if use_sampler:
        print(">>> SingleLoader: MODE = PK SAMPLER")
        df = pd.read_csv(resolve_metadata_path(config['dataset_dir'], 'train'))
        unique_ids = sorted(df['id'].unique())
        id_to_label = {id_val: i for i, id_val in enumerate(unique_ids)}
        labels_list = [id_to_label[row['id']] for _, row in df.iterrows()]
        train_dataloader = DataLoader(
            train_data,
            batch_sampler=UniqueIdBatchSampler(labels_list, batch_size=config['batch_size']),
            num_workers=config['num_workers'],
        )
    else:
        train_dataloader = DataLoader(
            train_data,
            batch_size=config['batch_size'],
            shuffle=True,
            num_workers=config['num_workers'],
        )

    test_dataloader = DataLoader(
        test_data,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
    )
    return train_dataloader, test_dataloader


def create_val_dataloader(config, transform, concat=False):
    """Tạo validation dataloader cho single hoặc concat (không shuffle, không augmentation)."""
    if concat:
        val_data = ConcatCustomPhotometricDatasetV2(
            config['dataset_dir'], 'val',
            config['type_1'], config['type_2'], transform,
        )
    else:
        val_data = CustomPhotometricDataset(
            config['dataset_dir'], 'val', transform, config['type']
        )
    batch_size = config.get('eval_batch_size', 64)
    return DataLoader(
        val_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config['num_workers'],
    )


def create_probe_gallery_dataloaders(config, transform, concat=False):
    """Tạo 2 dataloader probe/gallery (shuffle=False) cho đánh giá open-set.

    Dùng split `probe` / `gallery` (1 ảnh/ID trong gallery).
    """
    if concat:
        probe_data = ConcatCustomPhotometricDatasetV2(
            config['dataset_dir'], 'probe',
            config['type_1'], config['type_2'], transform
        )
        gallery_data = ConcatCustomPhotometricDatasetV2(
            config['dataset_dir'], 'gallery',
            config['type_1'], config['type_2'], transform
        )
    else:
        probe_data = CustomPhotometricDataset(
            config['dataset_dir'], 'probe', transform, config['type']
        )
        gallery_data = CustomPhotometricDataset(
            config['dataset_dir'], 'gallery', transform, config['type']
        )

    batch_size = config.get('eval_batch_size', 64)
    probe_loader = DataLoader(
        probe_data, batch_size=batch_size, shuffle=False,
        num_workers=config['num_workers'],
    )
    gallery_loader = DataLoader(
        gallery_data, batch_size=batch_size, shuffle=False,
        num_workers=config['num_workers'],
    )
    return probe_loader, gallery_loader
