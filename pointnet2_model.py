import torch
import torch.nn as nn
import torch.nn.functional as F

class PointNetSetAbstraction(nn.Module):
    def __init__(self, in_channel, mlp):
        super().__init__()
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv1d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm1d(out_channel))
            last_channel = out_channel

    def forward(self, x):
        for conv, bn in zip(self.mlp_convs, self.mlp_bns):
            x = F.relu(bn(conv(x)))
        # Global max pooling across 3D points
        x = torch.max(x, 2)[0]
        return x

class AlzheimersPointNetPP(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        # 4 input channels: (x, y, z, intensity)
        self.sa1 = PointNetSetAbstraction(in_channel=4, mlp=[64, 128, 256])
        self.fc1 = nn.Linear(256, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(0.4)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        # x shape: (batch_size, 4, num_points)
        feat = self.sa1(x)
        feat = self.drop1(F.relu(self.bn1(self.fc1(feat))))
        logits = self.fc2(feat)
        return logits

if __name__ == "__main__":
    sample_point_cloud = torch.randn(8, 4, 1024)
    model = AlzheimersPointNetPP(num_classes=4)
    output = model(sample_point_cloud)
    print("Model Output Shape:", output.shape)
