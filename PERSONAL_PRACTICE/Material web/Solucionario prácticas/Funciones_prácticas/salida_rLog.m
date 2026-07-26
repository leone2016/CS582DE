function yhat = salida_rLog(X,w)
m = size(X,1);
Xaum = [ones(m,1) X];
z = Xaum*w;
yhat = 1 ./ (1 + exp(-z));
yhat = double(yhat > 0.5);