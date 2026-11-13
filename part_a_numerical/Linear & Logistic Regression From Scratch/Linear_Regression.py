import time
import numpy as np 
class LinearRegressionNumPy:
    def __init__(self,lr=0.01,epochs=1000):
        self.lr=lr
        self.epochs=epochs
        self.w=None
        self.b=None
        self.loss_history=[]
    def compute_cost(self,x,y):
        m=x.shape[0]
        y_hat=np.dot(x,self.w)+self.b
        cost=(1/(2*m))*np.sum((y_hat-y)**2)
        return cost
    def fit_gradient_descent(self,x,y):
        m,n=x.shape
        self.w=np.zeros((n,1))
        self.b=0.0
        start_time=time.time()
        for epoch in range(self.epochs):
            y_hat=np.dot(x,self.w)+self.b
            error=y_hat-y
            # Vectorized Analytical Gradients
            dw=(1/m)*np.dot(x.T,error)
            db=(1/m)*np.sum(error)
            
            # Parameter Updates
            self.w-=self.lr*dw
            self.b-=self.lr*db
            # record cost
            cost=self.compute_cost(x,y)
            self.loss_history.append(cost)
            
        execution_time = time.time() - start_time
        return execution_time
    def fit_normal_equation(self, X, y):
        start_time = time.time()
        m = X.shape[0]
        
        # Augment X with a column of ones for bias
        X_aug = np.hstack([np.ones((m, 1)), X])
        
        # Closed-form solution: theta = (X_aug^T * X_aug)^(-1) * X_aug^T * y
        theta = np.linalg.inv(X_aug.T @ X_aug) @ X_aug.T @ y
        
        execution_time = time.time() - start_time
        
        b_normal = theta[0, 0]
        w_normal = theta[1:]
        
        return w_normal, b_normal, execution_time
