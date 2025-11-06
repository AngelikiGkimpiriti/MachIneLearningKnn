 ## Overview

The project supports K-Nearest Neighbors and includes performance evaluation using metrics like accuracy, precision, recall, F1-score, and ROC-AUC.
It handles the complete process  from data loading and preprocessing to training and model evaluation  using both Scikit-learn tools and custom helper functions.


Key Features

Modular design using custom_functions for:

Dataset handling

Encoding categorical data

Scaling numerical data

Use of KNN-trained model to handle classification of input

Model evaluation and ROC-AUC visualization

Train/test split and performance evaluation

Visual analysis using confusion matrices and ROC curves

## Dataset



## Setup
1. Clone this repo
2. Run `pip install -r requirements.txt`
3. Execute 'python knn.py' from inside the src directory.

## How to run
1.Modify the parameters given in line 39 of the knn.py file in the src folder according to which you want to make the classification. The parameters provided must be one of the features of the dataset.


2.For testing:
 -Activate the virtual environment
 -From the root folder of the project run 'python -m unittest tests.test_file' in the command line

 3.To make your own predictions based on user input, look to lines 66-69 to give your values. The code is currently commented out.