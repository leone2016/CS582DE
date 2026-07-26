function r = salida_kmeans(Xnew,C)
m = size(Xnew,1);
k = size(C,1);
asignaciones = zeros(m,1);
for i=1:m
    x_i = Xnew(i,:);
    Xrepeated = repmat(x_i,k,1);
    distancias = sum((Xrepeated - C).^2,2);
    [~,asignaciones(i)] = min(distancias);
end
r = asignaciones;