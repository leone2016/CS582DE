function r = aprendiz_kmeans2(X,k,n_iter)
[m,~] = size(X);
asignaciones = zeros(m,1);
centroides = X(randperm(size(X,1),k),:);
for iteracion = 1:n_iter
    fprintf('Realizando iteración #%d...\n',iteracion)
    for i=1:m
        x_i = X(i,:);
        Xrepeated = repmat(x_i,k,1);
        distancias = sum((Xrepeated - centroides).^2,2);
        [~,asignaciones(i)] = min(distancias);
    end
    for j=1:k
        indices = asignaciones==j;
        X_j = X(indices,:);
        centroides(j,:) = sum(X_j)/size(X_j,1);
    end
end
r = centroides;