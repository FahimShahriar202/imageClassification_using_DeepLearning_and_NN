# Image Classification with Deep Learning and CNNs

## Project Overview

This project focuses on image classification using deep learning on the CIFAR-10 dataset. I developed a fully connected Dense Neural Network as a baseline and a Convolutional Neural Network (CNN) to compare their performance.

The main objective is to understand how convolutional layers improve image classification accuracy while reducing the number of trainable parameters. Both models are evaluated using test accuracy, test loss, training curves and parameter counts. The CNN is further evaluated using a confusion matrix and misclassified images.

## Technologies Used

-   Python
-   TensorFlow and Keras
-   NumPy
-   Pandas
-   Matplotlib
-   Scikit-learn
-   Jupyter Notebook

## Dataset

The CIFAR-10 dataset contains 60,000 RGB images of size 32 × 32 pixels across 10 classes.

Classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship and truck.

  Dataset Split     Number of Images
  --------------- ------------------
  Training                    45,000
  Validation                   5,000
  Testing                     10,000
  Total                       60,000

The dataset is loaded directly using `tensorflow.keras.datasets.cifar10`.

## Project Workflow

1.  Load and visualize sample images from CIFAR-10.
2.  Normalize pixel values from 0--255 to 0--1.
3.  Create training and validation sets using stratified splitting.
4.  Build and train a Dense Neural Network.
5.  Build and train a Convolutional Neural Network.
6.  Visualize training and validation accuracy and loss.
7.  Compare model performance on the test dataset.
8.  Analyze the CNN confusion matrix and misclassified images.

## Model Architectures

### Dense Neural Network (Baseline)

The baseline model flattens each image into 3,072 input values and passes them through fully connected layers.

``` text
Input (32 × 32 × 3)
    ↓
Flatten (3072)
    ↓
Dense (512, ReLU)
    ↓
Dense (256, ReLU)
    ↓
Dense (128, ReLU)
    ↓
Dense (10, Softmax)
```

### Convolutional Neural Network (CNN)

The CNN uses three convolutional blocks with 32, 64 and 128 filters. Each block contains two 3 × 3 convolutional layers with batch normalization and ReLU activation, followed by max pooling and dropout.

``` text
Input (32 × 32 × 3)
    ↓
Conv Block (32 filters)
    ↓
Conv Block (64 filters)
    ↓
Conv Block (128 filters)
    ↓
Flatten (2048)
    ↓
Dense (128, ReLU)
    ↓
Dropout (0.5)
    ↓
Dense (10, Softmax)
```

Each convolutional block uses 2 × 2 max pooling and a dropout rate of 0.25.

## Training Configuration

  Parameter                 Value
  ------------------------- ---------------------------------
  Optimizer                 Adam
  Loss Function             Sparse Categorical Crossentropy
  Evaluation Metric         Accuracy
  Maximum Epochs            30
  Batch Size                64
  Early Stopping Monitor    Validation loss
  Early Stopping Patience   5
  Restore Best Weights      True
  Random Seed               42

## Model Performance

  Model                            Test Accuracy    Test Loss   Trainable Parameters
  ------------------------------ --------------- ------------ ----------------------
  Dense Neural Network                    46.97%       1.4944              1,738,890
  Convolutional Neural Network        **83.45%**   **0.5383**            **551,018**

The CNN achieved an accuracy improvement of 36.48 percentage points while using approximately 68.31% fewer trainable parameters than the Dense Neural Network.

## CNN Evaluation

### Per-Class Accuracy

  Class          Test Accuracy
  ------------ ---------------
  Airplane               86.0%
  Automobile             91.2%
  Bird                   68.8%
  Cat                    64.4%
  Deer                   87.7%
  Dog                    76.2%
  Frog                   87.6%
  Horse                  93.0%
  Ship                   88.8%
  Truck                  90.8%

The CNN correctly classified 8,345 out of 10,000 test images. Horse had the highest class accuracy while cat had the lowest.

### Error Analysis

A confusion matrix and five randomly selected misclassified images are used to understand the CNN's mistakes. Similar visual features between animal classes, low image resolution, unusual poses and distracting backgrounds are possible reasons for incorrect predictions.

### Overfitting Analysis

The Dense Neural Network showed a noticeable gap between training and validation performance. Its training stopped after 13 epochs, while CNN training stopped after 28 epochs. The CNN showed a smaller accuracy gap. Dropout, batch normalization and early stopping were used in the CNN training process.

## Why CNN Performs Better

Unlike a dense network, a CNN explicitly learns local spatial patterns using convolutional filters. Weight sharing reduces the number of parameters required, while deeper layers combine simpler features into more complex patterns. Max pooling reduces spatial dimensions and helps the network handle small changes in object position.

## Installation and Setup

Install the required libraries:

``` bash
pip install tensorflow numpy pandas matplotlib scikit-learn jupyter
```

Launch Jupyter Notebook:

``` bash
jupyter notebook
```

Open `image_classification_with_deep_learning_and_cnns.ipynb` and run all cells in order. The CIFAR-10 dataset will be downloaded automatically if it is not already cached.

The recorded experiment used TensorFlow 2.21.0 with GPU availability. A GPU is recommended for faster training but is not required. Results and training time may vary across environments.

## Project Structure

``` text
.
├── image_classification_with_deep_learning_and_cnns.ipynb
└── README.md
```

## Future Improvements

-   Apply data augmentation using random flips, shifts and zoom.
-   Experiment with deeper CNN architectures and residual connections.
-   Use learning rate scheduling to improve training.
-   Explore transfer learning with pretrained models.
-   Improve classification performance for cat, bird and dog images.

## Conclusion

Through this project, I gained practical experience in building and evaluating deep learning models for image classification. The results demonstrate how CNNs can learn spatial features more effectively than fully connected networks while using fewer trainable parameters. This project also helped me understand overfitting, regularization, model evaluation and error analysis.
