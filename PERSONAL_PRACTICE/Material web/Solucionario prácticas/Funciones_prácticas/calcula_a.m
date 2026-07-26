function a = calcula_a(X,c,i)
xi = X(i,:);
ci = c(i);
X_ci = X(c==ci,:);
n_ci = size(X_ci,1);
di = zeros(n_ci,1);
for i = 1:n_ci
    Xi = [X_ci(i,:);xi];
    di(i) = pdist(Xi,'euclidean');
end
a = sum(di)/(n_ci-1);