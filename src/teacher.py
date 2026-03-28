import torch
import torch.nn as nn
import torch.nn.functional as F

class TeacherNet(nn.Module):
    def __init__(self):
        super(TeacherNet, self).__init__()
        
        # --- FEATURE EXTRACTION BLOCK ---
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        
        self.pool = nn.MaxPool2d(2, 2)
        
        # --- CLASSIFICATION BLOCK ---
        # 256 * 8 * 8 = 16384
        self.fc1 = nn.Linear(256 * 8 * 8, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, 10)

    def forward(self, x):
        acts = {}
        
        x = F.relu(self.conv1(x))
        acts['conv1'] = x
        x = self.pool(x)
        
        x = F.relu(self.conv2(x))
        acts['conv2'] = x
        x = self.pool(x)
        
        x = F.relu(self.conv3(x))
        acts['conv3'] = x
        
        x = x.view(-1, 256 * 8 * 8)
        
        x = F.relu(self.fc1(x))
        acts['fc1'] = x
        
        x = F.relu(self.fc2(x))
        acts['fc2'] = x
        
        output = self.fc3(x)
        return F.log_softmax(output, dim=1), acts
