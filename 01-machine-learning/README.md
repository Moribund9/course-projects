# Machine Learning Projects

This directory contains three machine-learning coursework projects covering multimodal retrieval, text classification, and neural-network optimization.

## Projects

### Image-text retrieval and compositional matching

The project uses OpenCLIP ViT-B/32 for image-text retrieval and compositional matching. It includes zero-shot retrieval, Winoground evaluation utilities, COCO order-based hard-negative fine-tuning, and an InfoNCE control experiment.

The recorded hard-negative experiment uses 5,000 training images, five random seeds, and five epochs. Internal validation accuracy increases from 0.7700 to 0.8048. The `image-text-retrieval/README.md` file documents the notebooks, result files, evaluation protocol, and data requirements.

### SMS classification

The project contains two notebooks for SMS or smishing classification. The documented notebook records data preparation, model training, validation, and test analysis. The original course dataset is excluded from the repository.

### MLP backpropagation and optimizer comparison

The project implements a NumPy multilayer perceptron, including forward propagation, backpropagation, learnable activation parameters, and a scikit-learn baseline. It compares full-batch gradient descent, SGD, Momentum, AdaGrad, and Adam on a red-wine quality classification task and several two-dimensional test functions.

## Reproduction notes

Each project includes its own dependencies and execution notes. Course datasets, model weights, checkpoints, and generated caches are excluded. Place required data in a user-selected working directory and update the first configuration cell or command-line argument before running the notebooks.
