function r = calculaECM(y,yhat)

r=sum((y-yhat).^2)/length(y);