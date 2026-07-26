function b = calcula_b(X,c,i)
xi = X(i,:);
ci = c(i);
clus = unique(c);
clus_externos = clus(clus~=ci);
n = length(clus_externos);
b_values = zeros(n,1);
for j = 1:n
    Xj = X(c==clus_externos(j),:);
    nj = size(Xj,1);
    dj = zeros(nj,1);
    for k = 1:nj
        Xk = [Xj(k,:);xi];
        dj(k) = pdist(Xk,'euclidean');
    end
    b_values(j) = sum(dj)/nj;
end
b = min(b_values);