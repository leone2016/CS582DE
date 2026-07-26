clc; clear; close all
%% MACHINE LEARNING CONCEPTUAL - EDITORIAL ALPHA ----------------------
%% PRÁCTICA 2. EVALUACIÓN DE ALGORITMOS DE MACHINE LEARNING
%% Por: Holger Ortega M.
%--------------------------------------------
%% 2. Cargar datos
load('matricesPr2.mat')
%% 4. Graficar datos
dibuClases(X,y)
%% 5. Graficar datos
figure
dibuClases(X2,y2)
%% 6. matriz de confusión
matrizC = confusionmat(y_animales,yhat_animales);
%% 8. error de clasificación
errorClasif = calculaEC(y_animales,yhat_animales);
%% 10. Matriz de confusión con confusionchart
figure
confusionchart(y3,yhat3);
%% 11. Cálculo de métricas
metriClas(y3,yhat3)
%% 13. Gráfico de datos de regresión - modelo a
figure
dibuRegresion(X4,y4,yhat4a)
%% 14. Gráfico de datos de regresión - modelo b
figure
dibuRegresion(X4,y4,yhat4b)
%% 16. Cálculo de ECM para yhat4a, yhat4b
error_a = calculaECM(y4,yhat4a);
error_b = calculaECM(y4,yhat4b);
%% 17. Cálculo de a(3), b(3) y s(3), clustering B
a3_B = calcula_a(X5,c_B,3);
b3_B = calcula_b(X5,c_B,3);
s3_B = calcula_s(X5,c_B,3);
%% 18. Cálculo de s(3), clustering C
s3_C = calcula_s(X5,c_C,3);
%% 19. Dataset Aggregation: carga, gráfico clusters, gráfico de silueta
dataClustering = readmatrix('dsCluster1.csv');
X_agg = dataClustering(:,1:2);
c_agg = dataClustering(:,3);
figure
gscatter(X_agg(:,1),X_agg(:,2),c_agg)
% d) Valores de silueta:
m_agg = size(X_agg,1);
i_sil = 0;
siluetas = zeros(m_agg,1);
for i = 1:m_agg
    siluetas(i) = calcula_s(X_agg,c_agg,i);
end
% e) Gráfico de silueta artesanal:
figure
bar(siluetas);
% f) Gráfico de silueta MATLAB:
figure
silhouette(X_agg, c_agg, 'Euclidean')
s = silhouette(X_agg, c_agg, 'Euclidean');
%a = sum(s-siluetas);

%% 20. Dataset Aggregation: cálculo de puntuación Davies-Bouldin
%a) Cálculo de índices D-B
evalu = evalclusters(X_agg,"kmeans","DaviesBouldin","KList",2:7);
%b) Gráfico de índices
figure
plot(evalu)
%c) Fowlkes-Mallows
FM_A = clustering_comparison(c_A, c_B);
FM_C = clustering_comparison(c_C, c_B);
%FM_D = clustering_comparison(c_B, c_C);
