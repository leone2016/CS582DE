clc; clear; close all
%% MACHINE LEARNING CONCEPTUAL - EDITORIAL ALPHA ----------------------
%% PRÁCTICA 5. APRENDIZAJE NO SUPERVISADO
%% Por: Holger Ortega M.
%--------------------------------------------
%% 2. Cargar datos
load('matricesPr5.mat')
%% 4. Graficar data kmeans
scatter(X_kmeans(:,1),X_kmeans(:,2));
%% 5. k-means sobre X_kmeans
k = 3; n_iter = 3;
C_ini = [-1 4
    2 5
    0 0]; % Inicialización
centroides = aprendiz_kmeans(X_kmeans,k,n_iter,C_ini);
%% 6. Probando historial_kmeans
historial = historial_kmeans(X_kmeans,k,n_iter,C_ini);
%% 7. Probando dibu_kmeans
dibu_kmeans(X_kmeans,historial)
%% 8. Cambio de parámetros
k2 = 4; n_iter2 = 21;
centroides_ini2 = [-10 -2
    5 -10
    15 10
    -10 15]; % Inicialización
historial2 = historial_kmeans(X_kmeans,k2,n_iter2,centroides_ini2);
dibu_kmeans(X_kmeans,historial2)
%% 10. Probando salida_kmeans
Xnew = [-10 -5
    0 -15
    -5 10
    10 -1
    ];
C = [-8.2 2.3
    6.8 4.8
    0.8 -4.1];
cluster_asign = salida_kmeans(Xnew,C);
%% 11. Clustering de vectores de X_kmeans
clustersX = salida_kmeans(X_kmeans,C);
figure;
for i=1:size(X_kmeans,1)
    switch clustersX(i)
        case 1
            scatter(X_kmeans(i,1),X_kmeans(i,2),'^b')
        case 2
            scatter(X_kmeans(i,1),X_kmeans(i,2),'ok','filled')
        case 3
            scatter(X_kmeans(i,1),X_kmeans(i,2),'ok')
    end
    hold on
end
%% 12. Inicialización aleatoria
centroides2 = aprendiz_kmeans2(X_kmeans,3,5);
%% 13. Aplicar PCA
[coeff,score] = pca(X_pca);
%% 14. Centrar X_pca
Xc = [X_pca(:,1)-mean(X_pca(:,1)),X_pca(:,2)-mean(X_pca(:,2))];
%% 15. Graficar data Xc y vectores principales
l_eigen = 1;
figure
scatter(Xc(:,1),Xc(:,2),'ob')
xlabel('x^{(1)}'); ylabel('x^{(2)}')
line([0 l_eigen*coeff(1,1)],[0 l_eigen*coeff(2,1)],'LineWidth',2,'Color','black');
line([0 l_eigen*coeff(1,2)],[0 l_eigen*coeff(2,2)],'LineWidth',1,'Color','black');
axis equal
%% 16. Graficar dirección de componente principal
figure;
scatter(Xc(:,1),Xc(:,2),'ob')
xlabel('x^{(1)}'); ylabel('x^{(2)}')
l_eigen = 11;
line([-l_eigen*coeff(1,1) l_eigen*coeff(1,1)],[-l_eigen*coeff(2,1) l_eigen*coeff(2,1)],'LineWidth',1,'Color','black','LineStyle','--');
axis equal
%% 17. Visualizar proyecciones
hold on
m = size(Xc,1);
a = repmat(score(:,1),1,2);
b = repmat(coeff(:,1)',m,1);
positions = a.*b;
for i = 1:m
    scatter(positions(i,1),positions(i,2),8,'MarkerEdgeColor',[0 0 0],'MarkerFaceColor',[1 0 0]);
    line([positions(i,1) Xc(i,1)],[positions(i,2) Xc(i,2)], 'Color','black');
end
%% 18. Clasificación iris con SVM
load fisheriris % carga el dataset Iris
svmIris = fitcecoc(meas,species);
yhat_test = predict(svmIris,Xiris_test);
figure
confusionchart(yiris_test,yhat_test)
%% 19. Vectores propios de iris
[coeffIris, scoreIris] = pca(meas);
%% 20. Obtener conjunto de test en 3D
Xc_iris = Xiris_test - mean(meas);
E3 = coeffIris(:,1:3);
Xiris_test3 = Xc_iris * E3; 
%% 21. Entrenar modelo SVM sobre Iris 3D
Xiris3 = scoreIris(:,1:3);
svmIris3 = fitcecoc(Xiris3,species);
yhat_test3 = predict(svmIris3, Xiris_test3);
figure
confusionchart(yiris_test,yhat_test3);
title('Matriz de confusión para data 3D')
%% 22. Gráficas
E2 = coeffIris(:,1:2);
Xiris_test2 = Xc_iris * E2; 
figure
subplot(2,1,1)
gscatter(Xiris_test2(:,1),Xiris_test2(:,2),yiris_test,'kbk','o*d')
xlabel('1a. componente'); ylabel('2a. componente');
title('Conjunto de prueba 2D')
E1 = coeffIris(:,1);
Xiris_test1 = Xc_iris * E1; 
subplot(2,1,2)
gscatter(Xiris_test1, zeros(size(Xiris_test1)), yiris_test, 'kbk', 'o*d');
legend('virginica','versicolor','setosa','Location','northeast');
xlabel('1a. componente');
title('Conjunto de prueba 1D')
ylim([-1 1])
set(gca,'yticklabel',[])
%% 23. PCA con Iris, 1D
Xiris1 = scoreIris(:,1);
svmIris1 = fitcecoc(Xiris1,species);
yhat_test1 = predict(svmIris1, Xiris_test1);
figure
confusionchart(yiris_test,yhat_test1);
%% 24. Cargar dataset -----------------------
dataVino = readmatrix('dataVino.xlsx');
%% 25. Formar conjuntos de entrenamiento y test
Xv = dataVino(:,2:end);
yv = dataVino(:,1);
Xv_train = [Xv(1:50,:);Xv(60:119,:);Xv(131:171,:)];
Xv_test = [Xv(51:59,:);Xv(120:130,:);Xv(172:178,:)];
yv_train = [yv(1:50,:);yv(60:119,:);yv(131:171,:)];
yv_test = [yv(51:59,:);yv(120:130,:);yv(172:178,:)];
%% 26. Entrenar kNN con k = 3, datos originales
yvhat_test = salida_kNN(Xv_train, yv_train, Xv_test, 3);
% Evaluar precisión del modelo
error_orig = calculaEC(yv_test,yvhat_test);
% Matriz de confusión
confusionchart(yv_test, yvhat_test);
title('Datos originales')
%% 29. Entrenar kNN con k = 3, datos normalizados
% Normalizar train y test -------------------
Xv_train_norm = miNorm(Xv_train);
Xv_test_norm = miNorm(Xv_test);
% Entrenar kNN con los datos normalizados
yvhat_norm = salida_kNN(Xv_train_norm, yv_train, Xv_test_norm, 3);
error_norm = calculaEC(yv_test,yvhat_norm);
% Matriz de confusión normalizados
figure
confusionchart(yv_test, yvhat_norm);
title('Datos normalizados')
%% 30. Entrenar kNN con k = 3, datos estandarizados
% Estandarizar train y test  -------------------
Xv_train_est = miEst(Xv_train);
Xv_test_est = miEst(Xv_test);
% Entrenar kNN con los datos estandarizados
yvhat_est = salida_kNN(Xv_train_est, yv_train, Xv_test_est, 3);
error_est = calculaEC(yv_test,yvhat_est);
% Matriz de confusión estandarizados
figure
confusionchart(yv_test, yvhat_est);
title('Datos estandarizados');
%% 31. Cargar y preparar dataset Letter Recognition
dataLetras = readtable('letter-recognition.data', 'FileType', 'text', ...
                 'Delimiter', ',', 'ReadVariableNames', false);
%% 32. Dividir en entrenamiento (70%) y test (30%)
X = dataLetras(:, 2:end); % Características (16 numéricas)
y = grp2idx(dataLetras.Var1); % Clase (letra)
Xl_train = X(1:14000, :);
yl_train = y(1:14000);
Xl_test   = X(14001:end, :);
yl_test   = y(14001:end);
%% 33. Definir tamaños crecientes del set de entrenamiento
m_values = 500:500:14000;
nm = length(m_values);

%% 34. Entrenar árboles (3 tipos) con diferentes valores de m
errTrain_1 = zeros(nm,1);
errTest_1   = zeros(nm,1);
errTrain_2  = zeros(nm,1);
errTest_2    = zeros(nm,1);
errTrain_3  = zeros(nm,1);
errTest_3    = zeros(nm,1);
for i = 1:nm
    m = m_values(i);
    Xm = Xl_train(1:m, :);
    ym = yl_train(1:m);

    % Prueba 1: Underfitting (árbol muy simple)
    tree1 = fitctree(Xm, ym, ...
        'MaxNumSplits', 5, ...      % árbol poco profundo
        'MinLeafSize', 50);

    % Prueba 2: Overfitting (árbol sin restricciones)
    tree2 = fitctree(Xm, ym,'MaxNumSplits', 1e8, 'MinLeafSize', 1, 'MinParentSize', 2, 'Prune', 'off');

    % Prueba 3: Good fit (balanceado)
    tree3 = fitctree(Xm, ym, ...
        'MaxNumSplits', 500, ...
        'MinLeafSize', 5, ...
        'MinParentSize', 10);
    

    % Predicciones
    yhat_Train1 = predict(tree1, Xm);
    yhat_Test1   = predict(tree1, Xl_test);
    yhat_Train2  = predict(tree2, Xm);
    yhat_Test2    = predict(tree2, Xl_test);
    yhat_Train3  = predict(tree3, Xm);
    yhat_Test3    = predict(tree3, Xl_test);

    % Errores de clasificación
    errTrain_1(i) = calculaEC(ym, yhat_Train1);
    errTest_1(i)   = calculaEC(yl_test, yhat_Test1);
    errTrain_2(i)  = calculaEC(ym, yhat_Train2);
    errTest_2(i)    = calculaEC(yl_test, yhat_Test2);
    errTrain_3(i)  = calculaEC(ym, yhat_Train3);
    errTest_3(i)    = calculaEC(yl_test, yhat_Test3);
end

%% 35. Graficar resultados árbol 1
figure;
plot(m_values, errTrain_1, '-o', 'Color', 'blue', 'MarkerFaceColor','blue'); hold on;
plot(m_values, errTest_1, '-s', 'Color', 'black');
ylim([0 1])
xlabel('m'); ylabel('Error');
legend('Train','Test', 'Location','northeast');
%title('Curvas de aprendizaje Árbol 1');
grid on;
%% 36. Graficar resultados árbol 2
figure;
plot(m_values, errTrain_2, '-o', 'Color', 'blue', 'MarkerFaceColor','blue');hold on;
plot(m_values, errTest_2, '-s', 'Color', 'black');
ylim([0 1])
xlabel('m'); ylabel('Error');
legend('Train','Test', 'Location','northeast');
%title('Curvas de aprendizaje Árbol 2');
grid on;
%% 37. Graficar resultados árbol 3
figure;
plot(m_values, errTrain_3, '-o', 'Color', 'blue', 'MarkerFaceColor','blue');hold on;
plot(m_values, errTest_3, '-s', 'Color', 'black');
ylim([0 1])
xlabel('m'); ylabel('Error');
legend('Train','Test', 'Location','northeast');
%title('Curvas de aprendizaje Árbol 3');
grid on;