import numpy as np 
from sklearn.datasets import make_moons
class LogisticRegressionNumPy:
    def __init__(self,lr=0.01,epochs=1000,l2_lambda=0.1):
        self.lr=lr
        self.epochs=epochs
        self.l2_lambda=l2_lambda
        self.w=None
        self.b=None
        self.loss_history=[]
    def sigmoid(self,z):
        z_clipped=np.clip(z,-250,250)
        return 1 / (1+np.exp(-z_clipped))
    def compute_loss(self,x,y):
        m=x.shape[0]
        z=np.dot(x,self.w)+self.b
        y_hat=self.sigmoid(z)
        eps=10**-15
        y_hat=np.clip(y_hat,eps,1-eps)
        bce_loss=((-1/m)*np.sum((y*np.log(y_hat)+(1-y)*(np.log(1-y_hat)))))
        l2_penalty=(self.l2_lambda/(2*m))*np.sum(self.w**2)
        return bce_loss+l2_penalty
    def fit(self,x,y):
        m,n=x.shape 
        self.w=np.zeros((n,1))
        self.b=0
        for epoch in range(self.epochs):
            z=np.dot(x,self.w)+self.b
            y_hat=self.sigmoid(z)
            error=y_hat-y
            dw=((1/m)*((x.T@error)))+((self.l2_lambda/m)*self.w)
            db=(1/m)*np.sum(error)
            self.w=self.w-self.lr*dw
            self.b=self.b-self.lr*db
            loss=self.compute_loss(x,y)
            self.loss_history.append(loss)
    def predict_proba(self,x):
        z=np.dot(x,self.w)+self.b
        return self.sigmoid(z)
    def predict(self,x,threshold=0.5):
        return (self.predict_proba(x) >= threshold).astype(int)
            
            
x_moons , y_moons=make_moons(n_samples=300,noise=0.2,random_state=42)
y_moons=y_moons.reshape(-1,1)
def map_feature(x1,x2,degree=3):
    out=[]
    for i in range(1,degree+1):
        for j in range(i+1):
            out.append((x1**(i-j))*(x2**j))
    return np.hstack(out)