import torch

from .task_losses import build_focal_task_losses
from .WeightClassMagLoss import WeightClassMagLoss

# Đặt seed toàn cục
seed = 42
torch.manual_seed(seed)

class ConcatMultiTaskLoss(torch.nn.Module):
    
    def __init__(self, metadata_path:str, loss_weight:dict):
        super(ConcatMultiTaskLoss, self).__init__()
        
        self.id_loss = WeightClassMagLoss(metadata_path)
        (
            self.gender_loss,
            self.spectacles_loss,
            self.facial_hair_loss,
            self.pose_loss,
            self.emotion_loss,
        ) = build_focal_task_losses()
        
        # hyper parameter
        self.spectacles_weight = loss_weight['loss_spectacles_weight']
        self.facial_hair_weight = loss_weight['loss_facial_hair_weight']
        self.pose_weight = loss_weight['loss_pose_weight']
        self.gender_weight = loss_weight['loss_gender_weight']
        self.emotion_weight = loss_weight['loss_emotion_weight']
        
        
    def forward(self, logits, y):
        (
            x_spectacles,
            x_facial_hair,
            x_pose,
            x_emotion,
            x_gender,
            x_id_logits, x_id_norm
        ) = logits
        
        id, gender, spectacles, facial_hair, pose, emotion = y[:, 0], y[:, 1], y[:, 2], y[:, 3], y[:, 4], y[:, 5]
        
        loss_spectacles = self.spectacles_loss(x_spectacles, spectacles)
        
        loss_facial_hair = self.facial_hair_loss(x_facial_hair, facial_hair)
        
        loss_pose = self.pose_loss(x_pose, pose)
        
        loss_emotion = self.emotion_loss(x_emotion, emotion)
        
        loss_gender = self.gender_loss(x_gender, gender)
        
        loss_id = self.id_loss(x_id_logits, id, x_id_norm)
        
        total_loss =    loss_id + \
                        loss_gender * self.gender_weight + \
                        loss_emotion * self.emotion_weight + \
                        loss_pose * self.pose_weight + \
                        loss_facial_hair * self.facial_hair_weight + \
                        loss_spectacles * self.spectacles_weight
        
        return (
            total_loss,
            loss_id,
            loss_gender,
            loss_emotion,
            loss_pose,
            loss_facial_hair,
            loss_spectacles
        )
    