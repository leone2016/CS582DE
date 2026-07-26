function r = aprendiz_kmeans(X,k,n_iter,C_ini)
[m,~] = size(X);
asignaciones = zeros(m,1);
centroides = C_ini;
for iteracion = 1:n_iter
    fprintf('Realizando iteración #%d...\n',iteracion)
    for i=1:m
        x_i = X(i,:);
        xrepeated = repmat(x_i,k,1);
        distancias = sum((xrepeated - centroides).^2,2);
        distancias = sqrt(distancias);
        [~,asignaciones(i)] = min(distancias);
    end
    for j=1:k
        indices = asignaciones==j;
        X_j = X(indices,:);
        centroides(j,:) = sum(X_j)/size(X_j,1);
    end
end
r = centroides;