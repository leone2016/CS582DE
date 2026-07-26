function r = calculaEC(y,yhat)
% r - error en proporción
r = nnz(y-yhat)/length(y);
