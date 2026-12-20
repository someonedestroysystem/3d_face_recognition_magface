import torch
from torch.nn import Linear

from .MTLFaceRecognition import MTLFaceRecognition
from .head.id import MagLinear

seed = 42
torch.manual_seed(seed)


class _ConcatFaceBase(torch.nn.Module):
    _backbone_attrs = ()

    def _backbones(self):
        return [getattr(self, name) for name in self._backbone_attrs]

    def _split_inputs(self, x):
        return [x[:, i, :, :, :] for i in range(len(self._backbone_attrs))]

    def _concat_embeddings(self, x):
        parts = [
            backbone.get_embedding(image)
            for backbone, image in zip(self._backbones(), self._split_inputs(x))
        ]
        return [torch.cat([part[i] for part in parts], dim=1) for i in range(6)]

    def train(self, mode=True):
        super().train(mode)
        if mode:
            for backbone in self._backbones():
                backbone.eval()
        return self

    def forward(self, x):
        embeddings = self._concat_embeddings(x)
        spectacles, facial_hair, pose, emotion, gender, id_embedding = embeddings
        return (
            self.spectacles_head(spectacles),
            self.facial_hair_head(facial_hair),
            self.pose_head(pose),
            self.emotion_head(emotion),
            self.gender_head(gender),
            *self.id_head(id_embedding),
        )

    def forward_eval(self, x):
        embeddings = self._concat_embeddings(x)
        spectacles, facial_hair, pose, emotion, gender, id_embedding = embeddings
        x_spectacles = self.spectacles_head(spectacles)
        x_facial_hair = self.facial_hair_head(facial_hair)
        x_pose = self.pose_head(pose)
        x_emotion = self.emotion_head(emotion)
        x_gender = self.gender_head(gender)
        x_id_logits, x_id_norm = self.id_head(id_embedding)
        logits = (
            x_spectacles, x_facial_hair, x_pose, x_emotion, x_gender,
            x_id_logits, x_id_norm,
        )
        result = (id_embedding, x_gender, x_pose, x_emotion, x_facial_hair, x_spectacles)
        return logits, result

    def get_result(self, x):
        spectacles, facial_hair, pose, emotion, gender, id_embedding = self._concat_embeddings(x)
        return (
            id_embedding,
            self.gender_head(gender),
            self.pose_head(pose),
            self.emotion_head(emotion),
            self.facial_hair_head(facial_hair),
            self.spectacles_head(spectacles),
        )

    def get_id_embedding_l2_norm(self, x):
        parts = [
            backbone.get_embedding(image)[5]
            for backbone, image in zip(self._backbones(), self._split_inputs(x))
        ]
        id_embedding = torch.cat(parts, dim=1)
        return torch.nn.functional.normalize(id_embedding, p=2, dim=1)


class ConcatMTLFaceRecognitionV3(_ConcatFaceBase):
    _backbone_attrs = ("mtl_normalmap", "mtl_albedo", "mtl_depthmap")

    def __init__(self, mtl_normalmap: MTLFaceRecognition, mtl_albedo: MTLFaceRecognition,
                 mtl_depthmap: MTLFaceRecognition, num_classes,
                 pose_out_dim: int = 2, pose_scale: float = 1.0):
        super().__init__()
        self.pose_out_dim = int(pose_out_dim)
        self.pose_mode = "regression" if self.pose_out_dim == 3 else "classification"
        self.pose_scale = float(pose_scale)
        self.mtl_normalmap = mtl_normalmap
        self.mtl_albedo = mtl_albedo
        self.mtl_depthmap = mtl_depthmap
        self.id_head = MagLinear(1536, num_classes)
        self.gender_head = Linear(1536, 2)
        self.emotion_head = Linear(1536, 2)
        self.facial_hair_head = Linear(1536, 2)
        self.pose_head = Linear(1536, self.pose_out_dim)
        self.spectacles_head = Linear(1536, 2)


class ConcatMTLFaceRecognitionV2(_ConcatFaceBase):
    _backbone_attrs = ("mtl_backbone1", "mtl_backbone2")

    def __init__(self, mtl_backbone1: MTLFaceRecognition,
                 mtl_backbone2: MTLFaceRecognition, num_classes,
                 pose_out_dim: int = 2, pose_scale: float = 1.0):
        super().__init__()
        self.pose_out_dim = int(pose_out_dim)
        self.pose_mode = "regression" if self.pose_out_dim == 3 else "classification"
        self.pose_scale = float(pose_scale)
        self.mtl_backbone1 = mtl_backbone1
        self.mtl_backbone2 = mtl_backbone2
        self.id_head = MagLinear(1024, num_classes)
        self.gender_head = Linear(1024, 2)
        self.emotion_head = Linear(1024, 2)
        self.facial_hair_head = Linear(1024, 2)
        self.pose_head = Linear(1024, self.pose_out_dim)
        self.spectacles_head = Linear(1024, 2)
