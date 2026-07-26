function Xest = miEst(X)
Xc = X - mean(X);
n = size(X,2);
stddesv = zeros(1,n);
for j =1:n
    stddesv(j) = std(X(:,j),1);
end
Xest = Xc ./ stddesv;