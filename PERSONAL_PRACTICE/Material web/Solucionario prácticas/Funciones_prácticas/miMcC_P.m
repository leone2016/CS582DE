function yhat = miMcC_P(X,w,Theta)
% Calcula la salida de una neurona de McCulloch-Pitts
% X - matriz [m x n]
s = X*w;
yhat = double(s > Theta);
