import numpy as np
from setup_data import load_and_split_data,evaluate_model

class MultipleLinearRegression():
    def __init__(self):
        self.beta=None
    def fit(self,X,Y):
        X = np.column_stack( (np.ones(X.shape[0]) , X))
        self.beta = np.linalg.solve( X.T @ X, X.T @Y )
        return self

    def predict(self,X_Te):
        X_Te = np.column_stack( (np.ones(X_Te.shape[0]) , X_Te) )
        return X_Te @ self.beta


if __name__=="__main__":
    X_Tr,X_Te,Y_Tr,Y_Te=load_and_split_data()
    model = MultipleLinearRegression()
    model.fit(X_Tr,Y_Tr)
    Y_Pred=model.predict(X_Te)
    print(f'Slope : {model.beta[1:]}')
    print(f'Intercept : {model.beta[0]}')
    mse,r2_score=evaluate_model(Y_Te,Y_Pred)
    print(f'Mean Squared Error : {mse}')
    print(f'R2 Score : {r2_score}')



    
