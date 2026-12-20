import torch

from .pose_loss import PoseRegressionLoss
from .task_losses import build_focal_task_losses
from .WeightClassMagLoss import WeightClassMagLoss

# Đặt seed toàn cục
seed = 42
torch.manual_seed(seed)

class MultiTaskLoss(torch.nn.Module):
    
    def __init__(self, metadata_path:str, loss_weight:dict):
        super(MultiTaskLoss, self).__init__()
        
        self.id_loss = WeightClassMagLoss(metadata_path)
        (
            self.gender_loss,
            self.spectacles_loss,
            self.facial_hair_loss,
            pose_focal_loss,
            self.emotion_loss,
        ) = build_focal_task_losses()
        self.pose_mode = str(loss_weight.get("pose_mode", "classification")).lower()
        if self.pose_mode == "regression":
            self.pose_loss = PoseRegressionLoss(
                scale=float(loss_weight.get("pose_scale", 90.0)),
                loss_type=loss_weight.get("pose_loss", "smooth_l1"),
                beta=float(loss_weight.get("pose_beta", 1.0)),
                mask_max_deg=loss_weight.get("pose_mask_max_deg"),
            )
        else:
            self.pose_loss = pose_focal_loss
        
        # hyper parameter
        self.spectacles_weight = loss_weight['loss_spectacles_weight']
        self.da_spectacles_weight = loss_weight['loss_da_spectacles_weight']
        self.facial_hair_weight = loss_weight['loss_facial_hair_weight']
        self.da_facial_hair_weight = loss_weight['loss_da_facial_hair_weight']
        self.pose_weight = loss_weight['loss_pose_weight']
        self.da_pose_weight = loss_weight['loss_da_pose_weight']
        self.gender_weight = loss_weight['loss_gender_weight']
        self.da_gender_weight = loss_weight['loss_da_gender_weight']
        self.emotion_weight = loss_weight['loss_emotion_weight']
        self.da_emotion_weight = loss_weight['loss_da_emotion_weight']
        
        
    def forward(self, logits, y):
        (
            (x_spectacles, x_da_spectacles), 
            (x_facial_hair, x_da_facial_hair),
            (x_pose, x_da_pose),
            (x_emotion, x_da_emotion),
            (x_gender, x_da_gender),
            x_id_logits, x_id_norm
        ) = logits
        
        id, gender, spectacles, facial_hair, emotion = (
            y[:, 0], y[:, 1], y[:, 2], y[:, 3], y[:, 5]
        )
        id = id.long()
        gender = gender.long()
        spectacles = spectacles.long()
        facial_hair = facial_hair.long()
        emotion = emotion.long()
        
        loss_spectacles = self.spectacles_loss(x_spectacles, spectacles)
        loss_da_spectacles = self.spectacles_loss(x_da_spectacles, spectacles)
        
        loss_facial_hair = self.facial_hair_loss(x_facial_hair, facial_hair)
        loss_da_facial_hair = self.facial_hair_loss(x_da_facial_hair, facial_hair)
        
        if self.pose_mode == "regression":
            pose_target = y[:, 6:9]
            loss_pose = self.pose_loss(x_pose, pose_target)
            loss_da_pose = self.pose_loss(x_da_pose, pose_target)
        else:
            pose = y[:, 4].long()
            loss_pose = self.pose_loss(x_pose, pose)
            loss_da_pose = self.pose_loss(x_da_pose, pose)
        
        loss_emotion = self.emotion_loss(x_emotion, emotion)
        loss_da_emotion = self.emotion_loss(x_da_emotion, emotion)
        
        loss_gender = self.gender_loss(x_gender, gender)
        loss_da_gender = self.gender_loss(x_da_gender, gender)
        
        loss_id = self.id_loss(x_id_logits, id, x_id_norm)
        
        total_loss =    loss_id + \
                        loss_gender * self.gender_weight + \
                        loss_da_gender * self.da_gender_weight + \
                        loss_emotion * self.emotion_weight + \
                        loss_da_emotion * self.da_emotion_weight + \
                        loss_pose * self.pose_weight + \
                        loss_da_pose * self.da_pose_weight + \
                        loss_facial_hair * self.facial_hair_weight + \
                        loss_da_facial_hair * self.da_facial_hair_weight + \
                        loss_spectacles * self.spectacles_weight + \
                        loss_da_spectacles * self.da_spectacles_weight
        
        return (
            total_loss,
            loss_id,
            loss_gender,
            loss_da_gender,
            loss_emotion,
            loss_da_emotion,
            loss_pose,
            loss_da_pose,
            loss_facial_hair,
            loss_da_facial_hair,
            loss_spectacles,
            loss_da_spectacles
        )
    