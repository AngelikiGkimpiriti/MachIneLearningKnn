
import pandas
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score


from sklearn import linear_model
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

from custom_functions.assessmentBusiness import assessmentBusiness1
from custom_functions.StandardInfo import StandardInfo1
from custom_functions.datasheetBusiness import datasetBusiness1
from custom_functions.ROC_AUC import ROC_AUC1
from custom_functions.encoding import enc
from custom_functions.scaling import scale
import os


def main():
    
  #1. Dataset Handling
  data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
  path1 = os.path.join(data_dir, 'winequality-red.csv')
  path2 =  os.path.join(data_dir, 'winequality-white.csv')
  full_df = datasetBusiness1(path1, path2)

    # 2.Encoding categorical data
  full_df = enc(full_df)

  print()
  print()
  print("=================================Standard Dataset Info===============================")
  #Standard Info
  StandardInfo1(full_df)


  # 3.X and y assignment
  X = full_df[["density"]] 
  y = full_df["is_red"]

  #4. Train and Test split
  # this test size seems to give the best assessment metrics
  X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)


  #5. Fit the KNN model on the full dataset
  knn = KNeighborsClassifier(n_neighbors=5)
  knn.fit(X_train, y_train)

  #6. Make predictions 
  predictions = knn.predict(X_test)
  print("=================================Prediction======================================")
  # Print predictions
  print("Predictions:", predictions)

  #7.Assessment
  print("================================Assessment will be on a pop-up=======================================")
  assessmentBusiness1(y_test, predictions)
  y_prob = knn.predict_proba(X_test)[:, 1]
  ROC_AUC1(y_test, y_prob)

  #8.Make a prediction
  #user_input=[[]]
  #results=knn.predict(user_input)
  #print(results)

if __name__ == "__main__":
    main()
