function [] = dibuMapa_kNN(X,y,k)
dibuClases2(X,y)
hold on
x1 = X(:,1); x2 = X(:,2);
delta_x1 = (max(x1)-min(x1))/40;
delta_x2 = (max(x2)-min(x2))/40;
for i=min(x1):delta_x1:max(x1)
    for j=min(x2):delta_x2:max(x2)
        yhat=salida_kNN(X,y,[i j],k);
        if yhat==1
            plot(i,j,'o', 'Color',[0.7 0.7 0.7])
        else
            plot(i,j,'.k')
        end
    end
end
dibuClases2(X,y)