# Data

The notebooks load Fashion-MNIST automatically with `tf.keras.datasets.fashion_mnist` (downloaded once, about 30 MB).

To work offline, download these four files from
https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion
and place them in this folder:

- train-images-idx3-ubyte.gz
- train-labels-idx1-ubyte.gz
- t10k-images-idx3-ubyte.gz
- t10k-labels-idx1-ubyte.gz

`src/fashion.py` uses these files when they are present; both sources contain identical data.
The .gz files are not stored in the repository because the training-images file is larger than GitHub's 25 MB web-upload limit.
