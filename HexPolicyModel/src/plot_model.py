from pathlib import Path

import matplotlib.pyplot as plt


def plotModel(historial_loss, historial_accuracy):
    epochs = list(range(1, len(historial_loss) + 1))
    fig, axes = plt.subplots(2, 1, sharex=True)

    axes[0].plot(epochs, historial_loss, label="loss")
    axes[0].set_ylabel("loss")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].plot(epochs, historial_accuracy, label="accuracy")
    axes[1].set_ylabel("accuracy")
    axes[1].set_xlabel("Época")
    axes[1].grid(True)
    axes[1].legend()

    fig.tight_layout()
    output = Path(__file__).resolve().parent / "grafica_entrenamiento.png"
    fig.savefig(output)
    plt.show()

