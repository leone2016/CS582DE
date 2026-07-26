function yhat = miRegresionLineal(X,y)
Xaum = [ones(size(X,1),1),X];
w = Xaum\y;
yhat = Xaum*w;