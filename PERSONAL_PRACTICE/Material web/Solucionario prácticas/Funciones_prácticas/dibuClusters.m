function [] = dibuClusters(X,c)
% por Holger Ortega
unicos = unique(c);
n_clusters = length(unicos);
if n_clusters == 2
    for i=1:size(X,1)
        if c(i)==unicos(1)
            scatter(X(i,1),X(i,2),25,'ok','LineWidth',1.4)
        else
            scatter(X(i,1),X(i,2),25,'*k')
        end
        hold on
    end
    
end
if n_clusters == 3
    for i=1:length(X)
        if c(i)==unicos(1)
            scatter(X(i,1),X(i,2),25,'ok','LineWidth',1.4)
        end
        if c(i)==unicos(2)
            scatter(X(i,1),X(i,2),25,'*k')
        end
        if c(i)==unicos(3)
            scatter(X(i,1),X(i,2),25,'dk','filled')
        end
        hold on
    end
end