function [] = dibu_kmeans(X,C_hist)
[k,~]=size(C_hist{1});
figure('Color', 'white');
scatter(X(:,1),X(:,2),50,[0.7 0.7 0.7],'LineWidth',1.2);
hold on
for n_cluster = 1:k
    centroides_n = [];
    for i = 1:length(C_hist)
        estos_centroides = C_hist{i};
        centroides_n = [centroides_n;estos_centroides(n_cluster,:)];
    end
    plot(centroides_n(:,1),centroides_n(:,2),'k','LineWidth',1.5)
    scatter(centroides_n(end,1),centroides_n(end,2),'k','MarkerFaceColor',[0 0 0])
end

        
        