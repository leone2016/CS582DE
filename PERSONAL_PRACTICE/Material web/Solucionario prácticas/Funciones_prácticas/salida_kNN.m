function r = salida_kNN(X,y,Xtest,k)
m_test = size(Xtest,1);
m = size(X,1);
yhat=zeros(m_test,1);
for i = 1:m_test
    fprintf('Analizando ejemplo número %d...\n',i);
    este_x = Xtest(i,:)';
    distancias = sum((X-repmat(este_x',m,1)).^2,2);
    [~,ind] = sort(distancias);
    k_ind = ind(1:k);
    y_votos = y(k_ind);
    yhat(i)=mode(y_votos);
end
r=yhat;