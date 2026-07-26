function r = aprendizPerceptron(X,y,w_ini)
W_values = w_ini';
w = w_ini;
n = length(y);
yhat = salidaPerceptron(X,w);
time=0;
fprintf('\nEl error de clasificación inicial es: %f\n',calculaEC(y,yhat))
while calculaEC(y,yhat)~=0
    time=time+1;
    for i=1:n
        fprintf('Entrando al while por %da. vez, instancia %d...\n',time,i)
        yhat_i = salidaPerceptron(X(i,:),w);
        if yhat_i ~= y(i)
            w = w + y(i)*[1;X(i,:)'];
            W_values = [W_values;w'];
        end
    end
    yhat = salidaPerceptron(X,w);
    fprintf('El error de clasificación ahora es: %f\n',calculaEC(y,yhat))
end
r = W_values;