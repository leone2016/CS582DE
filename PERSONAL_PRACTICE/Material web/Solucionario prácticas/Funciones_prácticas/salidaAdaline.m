function yhat = salidaAdaline(X,w)
Xaum = [ones(size(X,1),1),X];
suma = Xaum*w;
yhat = suma;
