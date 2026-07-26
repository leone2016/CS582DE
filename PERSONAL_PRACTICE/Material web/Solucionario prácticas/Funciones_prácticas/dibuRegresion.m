function [] = dibuRegresion(X,y,yhat)
[X,I] = sort(X);
y = y(I);
yhat = yhat(I);
scatter(X,y,25,'ok','LineWidth',1.4)
hold on;
scatter(X,yhat,'k','*')
plot(X,yhat,'--', 'Color',[0.6 0.6 0.6], 'LineWidth', 2.5)