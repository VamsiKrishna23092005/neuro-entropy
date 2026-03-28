import matplotlib.pyplot as plt

def plot_information_plane(mi_xt, mi_ty, layers, filename="information_plane.png"):
    """
    mi_xt: List of MI(Input; Layer) for each layer
    mi_ty: List of MI(Layer; Output) for each layer
    """
    plt.figure(figsize=(10, 6))
    plt.plot(mi_xt, mi_ty, marker='o', linestyle='-', color='b')
    
    for i, txt in enumerate(layers):
        plt.annotate(txt, (mi_xt[i], mi_ty[i]), textcoords="offset points", xytext=(0,10), ha='center')
        
    plt.xlabel('Complexity: I(X; Z) [bits]')
    plt.ylabel('Performance: I(Z; Y) [bits]')
    plt.title('The Information Plane: Neuro-Entropy Analysis')
    plt.grid(True)
    plt.savefig(filename)
    print(f"Information Plane saved to {filename}")
