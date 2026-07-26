function r = calculaEAda(y,yhat)
r=sum((y-yhat).^2)/2;