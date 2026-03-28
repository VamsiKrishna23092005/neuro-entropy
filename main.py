import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, TensorDataset
import torch.nn.functional as F

import os
import argparse

from src.teacher import TeacherNet
from src.mine import MINENet, calculate_mine_loss
from src.student import StudentNet
from src.benchmark import run_benchmark
from src.visualize import plot_information_plane

def get_dataloaders(batch_size=64, subset=False):
    if subset:
        x_train = torch.randn(100, 3, 32, 32)
        y_train = torch.randint(0, 10, (100,))
        train_dataset = TensorDataset(x_train, y_train)
        
        x_test = torch.randn(20, 3, 32, 32)
        y_test = torch.randint(0, 10, (20,))
        test_dataset = TensorDataset(x_test, y_test)
    else:
        from torchvision import datasets, transforms
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        train_dataset = datasets.CIFAR10('./data', train=True, download=True, transform=transform)
        test_dataset = datasets.CIFAR10('./data', train=False, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader

# Phase 1: train
def phase1_train_teacher(model, train_loader, epochs=1, device='cpu'):
    print("\n--- Phase 1: Training Fat Teacher (CIFAR-10) ---")
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.NLLLoss()
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output, _ = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs} - Teacher Loss: {total_loss/len(train_loader):.4f}")
    
    os.makedirs('models', exist_ok=True)
    torch.save(model.state_dict(), 'models/teacher.pth')
    return model

# Phase 2: extract all layer MI (10 epochs standard)
def phase2_estimate_mi_all(teacher_model, train_loader, epochs=10, device='cpu'):
    print(f"\n--- Phase 2: MINE Profiling ({epochs} Epochs per layer) ---")
    teacher_model.eval()
    
    layers = ['conv1', 'conv2', 'conv3', 'fc1', 'fc2']
    mi_xt_scores = []
    mi_ty_scores = []
    
    x_dim = 3 * 32 * 32
    y_dim = 10 
    
    for layer in layers:
        print(f"Profiling Information Bottleneck for: {layer}")
        
        var_dim = None
        for data, _ in train_loader:
            data = data.to(device)
            _, acts = teacher_model(data)
            var_dim = acts[layer].view(acts[layer].size(0), -1).size(1)
            break
            
        mine_xt = MINENet(x_dim, var_dim).to(device)
        mine_ty = MINENet(var_dim, y_dim).to(device)
        
        opt_xt = optim.Adam(mine_xt.parameters(), lr=1e-3)
        opt_ty = optim.Adam(mine_ty.parameters(), lr=1e-3)
        
        for epoch in range(epochs):
            total_xt, total_ty = 0, 0
            for data, target in train_loader:
                data, target = data.to(device), target.to(device)
                
                x_flat = data.view(data.size(0), -1)
                y_onehot = F.one_hot(target, num_classes=10).float()
                
                with torch.no_grad():
                    _, acts = teacher_model(data)
                    z_flat = acts[layer].view(acts[layer].size(0), -1)
                
                # Update MINE for X->Z
                opt_xt.zero_grad()
                loss_xt = calculate_mine_loss(mine_xt, x_flat, z_flat)
                loss_xt.backward()
                opt_xt.step()
                total_xt += -loss_xt.item()
                
                # Update MINE for Z->Y
                opt_ty.zero_grad()
                loss_ty = calculate_mine_loss(mine_ty, z_flat, y_onehot)
                loss_ty.backward()
                opt_ty.step()
                total_ty += -loss_ty.item()
                
            if epoch == epochs - 1:
                final_xt = total_xt / len(train_loader)
                final_ty = total_ty / len(train_loader)
                mi_xt_scores.append(final_xt)
                mi_ty_scores.append(final_ty)
                print(f"  -> I(X; Z) = {final_xt:.4f} | I(Z; Y) = {final_ty:.4f}")
            
    return mi_xt_scores, mi_ty_scores, layers

def phase3_visualize(mi_xt, mi_ty, layers):
    print("\n--- Phase 3: Visualizing XAI Profile ---")
    plot_information_plane(mi_xt, mi_ty, layers, filename="information_plane.png")

def phase4_distill_student(teacher_model, train_loader, epochs=1, alpha=0.5, device='cpu'):
    print("\n--- Phase 4: Structural Pruning & Distillation ---")
    student = StudentNet().to(device)
    optimizer = optim.Adam(student.parameters(), lr=1e-3)
    
    teacher_model.eval()
    mse_loss = nn.MSELoss()
    ce_loss = nn.NLLLoss()
    
    for epoch in range(epochs):
        student.train()
        total_loss = 0
        
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            
            with torch.no_grad():
                t_out, _ = teacher_model(data)
                
            s_out = student(data)
            
            loss_mse = mse_loss(s_out, t_out)
            loss_ce = ce_loss(s_out, target)
            loss = alpha * loss_mse + (1 - alpha) * loss_ce
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs} - Distillation Loss: {total_loss/len(train_loader):.4f}")
        
    os.makedirs('models', exist_ok=True)
    torch.save(student.state_dict(), 'models/student.pth')
    return student

def main():
    parser = argparse.ArgumentParser(description="XAI Optimization Pipeline")
    parser.add_argument('--test-run', action='store_true', help="Use a small subset for fast testing")
    parser.add_argument('--mode', type=str, default='full', choices=['full', 'benchmark'], help="Run full pipeline or benchmark only")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Executing High-End Research Profiling on: {device}")
    
    teacher = TeacherNet().to(device)
    student = StudentNet().to(device)
    
    if args.mode == 'benchmark':
        print("\n--- Running in Benchmark Mode ---")
        if os.path.exists('models/teacher.pth') and os.path.exists('models/student.pth'):
            teacher.load_state_dict(torch.load('models/teacher.pth'))
            student.load_state_dict(torch.load('models/student.pth'))
        else:
            print("Warning: Pre-trained models not found in models/. Generating dummy weights for benchmark.")
    else:
        train_loader, _ = get_dataloaders(subset=args.test_run)
        
        teacher_epochs = 1 if args.test_run else 5
        mine_epochs = 2 if args.test_run else 10 # standard 10 epochs profiling requested by user
        distill_epochs = 1 if args.test_run else 5
        
        teacher = phase1_train_teacher(teacher, train_loader, epochs=teacher_epochs, device=device)
        mi_xt, mi_ty, layers = phase2_estimate_mi_all(teacher, train_loader, epochs=mine_epochs, device=device)
        phase3_visualize(mi_xt, mi_ty, layers)
        student = phase4_distill_student(teacher, train_loader, epochs=distill_epochs, device=device)
    
    print("\n--- Phase 5: Executing Top-Tier Inference Profiler ---")
    print("Benchmarking Heavy Teacher...")
    t_stats = run_benchmark(teacher, device=device)
    for k, v in t_stats.items(): print(f"  {k}: {v}")
    
    print("\nBenchmarking Structurally Compressed Student...")
    s_stats = run_benchmark(student, device=device)
    for k, v in s_stats.items(): print(f"  {k}: {v}")
    
    print("\nNeuro-Entropy Pipeline Completed Successfully!")

if __name__ == "__main__":
    main()
