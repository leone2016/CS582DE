function s = calcula_s(X,c,i)
a = calcula_a(X,c,i);
b = calcula_b(X,c,i);
s = (b - a)/max(a,b);