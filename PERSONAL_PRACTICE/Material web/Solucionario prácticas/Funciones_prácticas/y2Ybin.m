function r = y2Ybin(y)
m = length(y);
num_clases = max(y);
etiquetas = 1:num_clases;
Ybin = zeros(m,num_clases);
diff = repmat(y,1,num_clases)-repmat(etiquetas,m,1);
indexes = diff==0;
Ybin(indexes)=1;
r = Ybin;
