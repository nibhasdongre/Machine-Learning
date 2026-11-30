import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error,r2_score
from sklearn.preprocessing import StandardScaler

def load_and_split_data():
    X,Y=fetch_california_housing(return_X_y=True)
    print(f' Shape and type of X ',X.shape," ",type(X))
    print(f' Shape and type of Y ',Y.shape," ",type(Y))
    X_Train,X_Test,Y_Train,Y_Test=train_test_split(X,Y,test_size=0.3,random_state=88)
    scaler = StandardScaler()
    X_Train = scaler.fit_transform(X_Train)
    X_Test = scaler.transform(X_Test)
    return X_Train,X_Test,Y_Train,Y_Test
def evaluate_model(Y_Te,Y_Pred):
    Y_Te = Y_Te.reshape(-1, 1)
    mse=mean_squared_error(Y_Te,Y_Pred)
    r2=r2_score(Y_Te,Y_Pred)
    return mse,r2