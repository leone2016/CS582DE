function Xnorm = miNorm(X)
Xc = X - mean(X);
rango = max(X)-min(X);
Xnorm = Xc ./ rango;