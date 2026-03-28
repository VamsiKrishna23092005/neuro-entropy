import torch

def export_to_c_header(model, filename="model_weights.h"):
    with open(filename, "w") as f:
        f.write("#ifndef MODEL_WEIGHTS_H\n#define MODEL_WEIGHTS_H\n\n")
        
        for name, param in model.named_parameters():
            if 'weight' in name or 'bias' in name:
                # Clean name for C variable
                c_name = name.replace('.', '_')
                data = param.detach().cpu().numpy().flatten()
                
                f.write(f"const float {c_name}[{len(data)}] = {{\n")
                # Write values in a comma-separated list
                f.write(", ".join([str(val) for val in data]))
                f.write("\n};\n\n")
        
        f.write("#endif")
    print(f"C header exported to {filename}")
