import time
import torch
import numpy as np

def run_benchmark(model, input_size=(1, 3, 32, 32), iterations=100, device='cpu'):
    """
    Measures the speed and memory efficiency of a given model.
    """
    model.to(device)
    model.eval() # Set to evaluation mode (disables Dropout/BatchNorm if they existed)
    
    # Create a dummy input tensor
    dummy_input = torch.randn(*input_size).to(device)
    
    # WARM-UP: Run 10 iterations to 'wake up' the processor/GPU.
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)
    
    # ACTUAL TIMING LOOP
    start_time = time.time()
    with torch.no_grad():
        for _ in range(iterations):
            _ = model(dummy_input)
            if hasattr(device, 'type') and device.type == 'cuda':
                torch.cuda.synchronize() # Ensures GPU finishes before we stop the clock
    end_time = time.time()
    
    # CALCULATIONS
    total_time = end_time - start_time
    avg_latency = (total_time / iterations) * 1000 # convert to milliseconds
    throughput = iterations / total_time # images per second
    
    # Parameters: Measures model 'weight' in Millions
    params = sum(p.numel() for p in model.parameters()) / 1e6 # Millions
    
    return {
        "Latency (ms)": round(avg_latency, 4),
        "Throughput (img/s)": round(throughput, 2),
        "Params (M)": round(params, 2)
    }
