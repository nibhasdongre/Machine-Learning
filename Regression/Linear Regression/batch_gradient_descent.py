import numpy as np
from setup_data import load_and_split_data,evaluate_model


class BatchGradientDescent():
    def __init__(self,epochs=100,learning_rate=0.01):
        self.intercept = 0
        self.slopes = None
        self.epochs = epochs
        self.learning_rate = learning_rate
        
    def fit(self,X,Y):
        Y = Y.reshape(-1, 1)
        self.slopes = np.ones((X.shape[1],1))
        print(f'Shape of slopes : {self.slopes.shape}')
        for i in range(self.epochs) : 
            intercept_derivative = - 2 *  np.sum( Y - X @ self.slopes - self.intercept) / (X.shape[0])
            slope_derivative     = - 2 * ( X.T @ (Y - X @ self.slopes - self.intercept)) / (X.shape[0])
            self.intercept -= self.learning_rate * intercept_derivative
            self.slopes -= self.learning_rate * slope_derivative
        return self.intercept, self.slopes
    def predict(self, X_Te):
        return X_Te @ self.slopes + self.intercept

if __name__=="__main__":
    X_Tr,X_Te,Y_Tr,Y_Te=load_and_split_data()
    Y_Tr = Y_Tr.reshape(-1, 1)
    Y_Te = Y_Te.reshape(-1, 1)
    model = BatchGradientDescent()
    model.fit(X_Tr,Y_Tr)
    Y_Pred=model.predict(X_Te)
    print(f'Slope : {model.slopes}')
    print(f'Intercept : {model.intercept}')
    mse,r2_score=evaluate_model(Y_Te,Y_Pred)
    print(f'Mean Squared Error : {mse}')
    print(f'R2 Score : {r2_score}')

