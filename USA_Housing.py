import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.constants import degree

df = pd.read_csv("USA_Housing.csv")



df = df.drop(labels= "Address",axis = 1) # For keeping only float64 columns



X = df.drop(labels= "Price",axis = 1)  #  X: Features (independent variables) used to predict the target variable y
y = df["Price"] # Target variable

sns.heatmap(df.corr(),annot = True) # No highly corelated data so no need to drop any column

from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test = train_test_split(X,y,train_size=0.8,random_state=16) # Seperated our variables for train test


from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# BEST DEGREE IS FINDED

#for degree in range(1,6):
#    pipeline = make_pipeline(StandardScaler(),PolynomialFeatures(degree),LinearRegression())
#    pipeline.fit(X_train,y_train)
#    y_pred = pipeline.predict(X_test)
#    score = r2_score(y_test,y_pred)
#    print(f"Degree {degree} ----> R_score = {score}")


scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train) # Standardization: Rescaling features to zero mean and unit variance.
X_test_scaled = scaler.transform(X_test)       # Ensures all features contribute equally and prevents dominance by large-scale features.


poly = PolynomialFeatures(degree=2) # Create polynomial features with degree 2

X_train_poly = poly.fit_transform(X_train_scaled) # Transform the training data with polynomial features
X_test_poly = poly.transform(X_test_scaled) # Transform the test data with polynomial features

linearization = LinearRegression() # Create a linear regression model

linearization.fit(X_train_poly,y_train) # Fit the model to the transformed training data


y_pred = linearization.predict(X_test_poly) # Predict target values for the test set

score = r2_score(y_test,y_pred) # Evaluate model performance using R² score (coefficient of determination)


# Print the R² score (how well the model predicts)
print(score) # 0.91 Accuracy



