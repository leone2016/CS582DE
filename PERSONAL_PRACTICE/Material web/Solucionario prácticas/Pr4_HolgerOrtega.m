clc; clear; close all
%% MACHINE LEARNING CONCEPTUAL - EDITORIAL ALPHA ----------------------
%% PRÁCTICA 4. APRENDIZAJE SUPERVISADO II
%% Por: Holger Ortega M.
%--------------------------------------------
%% 2. Cargar datos
load('matricesPr4.mat')
%% 3. Separar matrices
X_nB1 = X_nB(y_nB==1,:);
X_nB2 = X_nB(y_nB==2,:);
%% 4. Probabilidades p(xi|y)
P_y1 = sum(X_nB1,1)/size(X_nB1,1);
P_y2 = sum(X_nB2,1)/size(X_nB2,1);
%% 5a. Likelihood P(xA|y=2)
xA = [1 0 0 0 1 1 1];
likeli2 = 1;
for i=1:length(xA)
    if xA(i)==1
        likeli2 = likeli2*P_y2(i);
    else
        likeli2 = likeli2*(1-P_y2(i));
    end
end
%% 5b. Prior: P(y=2)
prior2 = size(X_nB2,1)/size(X_nB,1);
% Numerador
numerador = likeli2*prior2;
%% 5c. Evidence: P(xA)
likeli1 = 1;
for i=1:length(xA)
    if xA(i)==1
        likeli1 = likeli1*P_y1(i);
    else
        likeli1 = likeli1*(1-P_y1(i));
    end
end
prior1 = size(X_nB1,1)/size(X_nB,1);
evidence = numerador + likeli1*prior1;
%% 5d. Posterior: P(y=2|xA)
posterior = numerador/evidence;
%% 6. Creación de árbol, automáticamente
% load fisheriris % carga el dataset Iris
% ctree = fitctree(meas,species); % crea el árbol
% view(ctree,'mode','graph') % genera el gráfico
%% 8. Creación de árbol, manualmente
dataIris = readmatrix('dataIris.xlsx');
Xiris = dataIris(:,1:4);
yiris = dataIris(:,end);
ctreeManual = fitctree(Xiris, yiris); % crea el árbol manualmente
view(ctreeManual, 'mode', 'graph'); % genera el gráfico del árbol manual
%% 9. Predicciones para nuevas flores
% Define new flower features for prediction
Xnew_iris = [5.9, 2.9, 4.6, 1.3
    6.2 3.1 5.3 1.9
    5.1 3.5 1.6 0.2];
% Predict the class of the new flower
yhatIris = predict(ctreeManual, Xnew_iris);