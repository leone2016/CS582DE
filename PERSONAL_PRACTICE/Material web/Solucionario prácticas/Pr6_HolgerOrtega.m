clc; clear; close all
%% MACHINE LEARNING CONCEPTUAL - EDITORIAL ALPHA ----------------------
%% PRÁCTICA CAPÍTULO 6. ALGORITMOS PIONEROS
%% Por: Holger Ortega M.
%--------------------------------------------
%% 2. Cargar datos
load('matricesPr6.mat')
%% 4. McCulloch-Pitts sobre vectores 3-D
X1_McCP = [x1';x2';x3';x4'];
w1 = [2;-1;-3];
Theta1 = 3;
yhat_McCP3 = miMcC_P(X1_McCP,w1,Theta1);
%% 5. McCulloch-Pitts sobre vectores 20-D
X2 = [x5';x6'];
Theta2 = 1;
yhat_McCP20 = miMcC_P(X2,w2,Theta2);
%% 6. McCulloch-Pitts sobre X_McCP, y_McCP
w3 = [2;-1];
Theta3 = 10;
yhat_McCP = miMcC_P(X_McCP,w3,Theta3);
%% 7, 8, 9
ec = calculaEC(y_McCP,yhat_McCP);
cm = confusionchart(y_McCP,yhat_McCP);
metriClas(y_McCP,yhat_McCP);
%% 10. graficar data
w_ini = [-30 2 3]';
dibuPerceptron(X_perc,y_perc,w_ini)
%% 12. Probar la función salidaPerceptron
yhat_Perc1 = salidaPerceptron(X_perc,w_ini);
%% 14. Prueba 1 de la función aprendizPerceptron
Xp=[-1 -1
    1 -1
    -1 1
    1 1];
yp = [-1;-1;-1;1];
wo1 = [0.5;1;1];
W_values1 = aprendizPerceptron(Xp,yp,wo1);
%% 15. Prueba 2 de la función aprendizPerceptron
W_values2 = aprendizPerceptron(X_perc,y_perc,w_ini);
%% 16. Graficar datos con pesos perceptrón - 6 últimos vectores de W_values
counter=1;
for i=size(W_values2,1)-5:size(W_values2,1)
    subplot(2,3,counter);
    counter=counter+1;
    dibuPerceptron(X_perc,y_perc,W_values2(i,:))
end
%% 18. Probar salidaAdaline con X_ada, primeras 4 instancias
X_ini = X_ada(1:4,:);
w_ini = [-2;5];
yhat_ini = salidaAdaline(X_ini,w_ini);
%% 20. Prueba función aprendizAdaline con data juguete
X_A = [-1 -1
    -1 2
    0 0
    1 0
    1 -1
    3 0];
y_A = [1;3;2;2;2;3];
w_ini = [0 0 0]';
gamma = 0.2;
nIter_max = 3;
res1 = aprendizAdaline(X_A,y_A,w_ini,gamma, nIter_max);
W_valuesA1 = res1{1};
%% 23. Leer archivo Concrete_Data
dataC = readmatrix("Concrete_Data.xls");
%% 24. Formar X_concreto y y_concreto
X_concreto = dataC(:,1:8);
y_concreto = dataC(:,end);
%% 25. Entrenar Adaline
w_iniC = 0.005*ones(9,1);
nIter_maxC = 20; 
res = aprendizAdaline(X_concreto,y_concreto,w_iniC,0.000001,nIter_maxC);
W_valuesC = res{1};
errores = res{2};
iteraciones = 0:nIter_maxC;
figure
plot(iteraciones, errores, 'b--o','MarkerSize',4, 'MarkerFaceColor',[0.5,0.5,0.5])
title('Evolución aprendizaje Adaline')
xlabel('# iteraciones')
ylabel('Error')
%% 26. Probar aprendizAdaline con X_ada, y_ada
w_iniA = [0.1;0.1];
nIter_maxA = 12; 
resA = aprendizAdaline(X_ada,y_ada,w_iniA,0.01,nIter_maxA);
W_valuesA = resA{1};
erroresA = resA{2};
%% 27. Gráfica resultados
x_plot = linspace(min(X_ada),max(X_ada))';
figure
counter=0;
for i=[1,75,149,373]
    counter=counter+1;
    subplot(2,2,counter);
    scatter(X_ada,y_ada);
    hold on;
    yhat_plot = salidaAdaline(x_plot,W_valuesA(i,:)');
    plot(x_plot,yhat_plot)
end
