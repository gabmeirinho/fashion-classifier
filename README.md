# Fashion classifier

A small neural network, written in PyTorch, that recognises 10 types of clothing in 28x28 images. It trains on [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) and is made to run on a Google Colab GPU.

## Run it on Colab

1. Open `train_on_colab.ipynb` in VS Code.
2. Choose **Select Kernel → Colab → New Colab Server → GPU → T4**.
3. Click **Run All**.

The notebook downloads the code from GitHub, so **push your changes before you run it**.

## Files

| File | What it does |
|---|---|
| `model.py` | The neural network |
| `data.py` | Downloads and prepares the images |
| `train.py` | Trains the model and saves the best version |
| `train_on_colab.ipynb` | Runs the training on Colab and shows the results |

## Things to try

- Train for longer: `python train.py --epochs 20`
- Change the learning rate: `python train.py --lr 0.003`
- Add another layer in `model.py`
