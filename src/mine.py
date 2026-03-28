import torch
import torch.nn as nn

class MINENet(nn.Module):
    def __init__(self, var1_dim, var2_dim):
        super(MINENet, self).__init__()
        self.fc1 = nn.Linear(var1_dim, 256)
        self.fc2 = nn.Linear(var2_dim, 256)
        self.fc3 = nn.Linear(256, 1)

    def forward(self, x, z):
        h1 = torch.relu(self.fc1(x))
        h2 = torch.relu(self.fc2(z))
        return self.fc3(h1 + h2)

def calculate_mine_loss(mine_net, x, z):
    """
    x: Batch of first variable (e.g., input image or layer)
    z: Batch of second variable (e.g., intermediate layer or label)
    """
    t_joint = mine_net(x, z)
    z_marginal = z[torch.randperm(z.size(0))]
    t_marginal = mine_net(x, z_marginal)
    mi_estimate = torch.mean(t_joint) - torch.log(torch.mean(torch.exp(t_marginal)) + 1e-8)
    return -mi_estimate
