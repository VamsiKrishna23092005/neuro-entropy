import torch
import torch.nn as nn
import torch.nn.functional as F

class StudentNet(nn.Module):
    def __init__(self):
        super(StudentNet, self).__init__()
        
        # --- FEATURE EXTRACTION BLOCK (Compressed to ~1/2 the filters) ---
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        self.pool = nn.MaxPool2d(2, 2)
        
        # --- CLASSIFICATION BLOCK (Compressed to ~1/2 the features) ---
        # 128 * 8 * 8 = 8192
        self.fc1 = nn.Linear(128 * 8 * 8, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        
        x = F.relu(self.conv3(x))
        
        x = x.view(-1, 128 * 8 * 8)
        
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        
        output = self.fc3(x)
        return F.log_softmax(output, dim=1)
