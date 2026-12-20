import torch
from torch import nn

# Đặt seed toàn cục
seed = 42
torch.manual_seed(seed)

class PoseDetectModule(nn.Module):
    def __init__(self, out_neurons: int = 2):
        super(PoseDetectModule, self).__init__()
        self.out_neurons = int(out_neurons)
        self.pose_embedding = nn.Sequential(
            nn.BatchNorm2d(512),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.pose_linear = nn.Linear(512, self.out_neurons)

    def forward(self, x_pose):
        x_pose = self.pose_embedding(x_pose)
        x_pose = self.pose_linear(x_pose)
        return x_pose