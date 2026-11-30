import numpy as np
from setup_data import load_and_split_data,evaluate_model
class SimpleLinearRegression():
    def __init__(self):
        self.intercept=None
        self.slope = None
    def fit(self,X,Y):
       self.slope = np.sum( (Y - np.mean(Y) )*(X - np.mean(X) ))/np.sum((X - np.mean(X) )**2)
       self.intercept= np.mean(Y) - self.slope * np.mean(X)
       return self.slope, self.intercept
    def predict(self,X_Te):
        return self.slope * X_Te + self.intercept


if __name__=="__main__":
    X_Tr,X_Te,Y_Tr,Y_Te=load_and_split_data()

    X_Tr=X_Tr[:, -1]
    model = SimpleLinearRegression()
    model.fit(X_Tr,Y_Tr)
    Y_Pred=model.predict(X_Te[:, -1])
    print(f'Slope : {model.slope}')
    print(f'Intercept : {model.intercept}')
    mse,r2_score=evaluate_model(Y_Te,Y_Pred)
    print(f'Mean Squared Error : {mse}')
    print(f'R2 Score : {r2_score}')



    
