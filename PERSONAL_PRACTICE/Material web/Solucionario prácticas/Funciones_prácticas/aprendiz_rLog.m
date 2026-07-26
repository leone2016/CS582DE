function r = aprendiz_rLog(X,y,T,alpha,w0)
m = size(X,1);
w = w0;
for t=1:T
    fprintf('\nIteración %d...',t)
    for i = 1:m
        x_iT = X(i,:);
        yhat_i = salida_rLog(x_iT, w);
        e_i = y(i) - yhat_i;
        w = w + alpha*e_i*[1 x_iT]';
    end
end
r = w;




