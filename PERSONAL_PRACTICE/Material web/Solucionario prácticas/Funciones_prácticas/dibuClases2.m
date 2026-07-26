function [] = dibuClases2(X,y)
% por Holger Ortega
unicos = unique(y);
n_clases = length(unicos);
if n_clases == 2
    for i=1:size(X,1)
        if y(i)==unicos(1)
            scatter(X(i,1),X(i,2),35,'ok','LineWidth',0.4)
        else
            scatter(X(i,1),X(i,2),40,'+k','LineWidth',1.2)
        end
        hold on
    end
    
end
if n_clases == 3
    for i=1:length(X)
        if y(i)==unicos(1)
            scatter(X(i,1),X(i,2),25,'ok','LineWidth',1.4)
        end
        if y(i)==unicos(2)
            scatter(X(i,1),X(i,2),25,'*k')
        end
        if y(i)==unicos(3)
            scatter(X(i,1),X(i,2),25,'dk','filled')
        end
        hold on
    end
end