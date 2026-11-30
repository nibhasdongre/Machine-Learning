import numpy as np
from setup_data import load_and_split_data,evaluate_model
from sklearn.utils import shuffle

class MiniBatchGradientDescent():
    def __init__(self,epochs=100,learning_rate=0.01,batch_size=1000):
        self.intercept = 0
        self.slopes = None
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        
    def fit(self,X,Y):
        Y = Y.reshape(-1, 1)
        X,Y = shuffle(X,Y,random_state=88)
        self.slopes = np.ones((X.shape[1],1))

        for i in range(self.epochs) : 

            X,Y = shuffle(X,Y,random_state=88 + 8*i)

            for j in range(0,X.shape[0],self.batch_size):

                X_batch = X [ j : j + self.batch_size]
                Y_batch = Y [ j : j + self.batch_size]
                residual = Y_batch - X_batch @ self.slopes - self.intercept
                intercept_derivative =  -2 * np.sum(residual) / X_batch.shape[0]
                slope_derivative     =  -2 * X_batch.T @ residual / X_batch.shape[0]
                self.intercept -= self.learning_rate * intercept_derivative
                self.slopes -= self.learning_rate * slope_derivative
        
        return self.intercept, self.slopes
    def predict(self, X_Te):
        return X_Te @ self.slopes + self.intercept

if __name__=="__main__":

    X_Tr,X_Te,Y_Tr,Y_Te=load_and_split_data()
    Y_Tr = Y_Tr.reshape(-1, 1)
    Y_Te = Y_Te.reshape(-1, 1)

    model = MiniBatchGradientDescent()
    model.fit(X_Tr,Y_Tr)
    Y_Pred=model.predict(X_Te)

    print(f'Slope : {model.slopes}')
    print(f'Intercept : {model.intercept}')

    mse,r2_score=evaluate_model(Y_Te,Y_Pred)
    print(f'Mean Squared Error : {mse}')
    print(f'R2 Score : {r2_score}')

