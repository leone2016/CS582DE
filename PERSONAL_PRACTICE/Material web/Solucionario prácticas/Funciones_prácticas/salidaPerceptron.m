function yhat = salidaPerceptron(X,w)
Xaum = [ones(size(X,1),1),X];
suma = Xaum*w;
yhat = 2.*(double(suma > 0))-1;