function r = aprendizAdaline(X,y,w_ini,gamma,nIter_max)
W_values = w_ini';
w = w_ini;
m = length(y);
yhat = salidaAdaline(X,w);
error = calculaEAda(y,yhat);
fprintf('Error inicial: %f\n',error);
errores = [error];
for n_iter = 1:nIter_max
    for i=1:m
        fprintf('Analizando iteración %d, instancia %d...\n',n_iter,i)
        x_i = X(i,:)';
        yhat_i = salidaAdaline(x_i',w);
        w = w + gamma*(y(i)-yhat_i)*[1;x_i];
        W_values = [W_values;w'];
    end
    yhat = salidaAdaline(X,w);
    error = calculaEAda(y,yhat);
    fprintf('Error actual: %f\n',error);
    errores = [errores;error];
end
r = {W_values, errores};