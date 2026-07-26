clc; clear; close all
%% MACHINE LEARNING CONCEPTUAL - EDITORIAL ALPHA ----------------------
%% PRÁCTICA 3. APRENDIZAJE SUPERVISADO I
%% Por: Holger Ortega M.
%--------------------------------------------
%% 2. Leer data de carros
dataCarros=readmatrix('carros.xlsx');
%% 3. crear vector de entrada
x_km = dataCarros(:,1);
%% 4.crear vector de salida
ycarros = dataCarros(:,end);
%% 6. Predicciones de modelo regresión lineal
yhat_km = miRegresionLineal(x_km,ycarros);
%% 7. Gráfico modelo lineal
dibuRegresion(x_km,ycarros,yhat_km); xlabel('km'); ylabel('precio')
%% 9. Carga matrices de datos
load('matricesPr3.mat')
%% 10. solución de regresión lineal data rl
yhat_1 = miRegresionLineal(X_rl,y_rl);
figure
dibuRegresion(X_rl,y_rl,yhat_1);xlabel('X'); ylabel('y')
title('Modelo lineal')
%% 11. Cálculo error cuadrático medio
error1 = calculaECM(y_rl,yhat_1);
%% 12. Cálculo y gráfico modelo cuadrático
X2 = [X_rl,X_rl.^2];
yhat_2 = miRegresionLineal(X2,y_rl);
figure; dibuRegresion(X_rl,y_rl,yhat_2);xlabel('X'); ylabel('y')
title('Modelo cuadrático')
%% 13. Error ECM para modelo cuadrático
error2 = calculaECM(y_rl,yhat_2);
%% 14. Modelo cúbico
X3 = [X_rl,X_rl.^2,X_rl.^3];
yhat_3 = miRegresionLineal(X3,y_rl);
figure; dibuRegresion(X_rl,y_rl,yhat_3);xlabel('X'); ylabel('y')
title('Modelo cúbico')
%% 15. Error modelo cúbico
error3 = calculaECM(y_rl,yhat_3);
%% 18. Comprobación función salida_rLog
w1 = 0.1*ones(12,1);
yhat18 = salida_rLog(X_rLog2,w1);
%% 20. Prueba de la función aprendiz_rLog -> w
w0 = zeros(12,1);
w_rLog = aprendiz_rLog(X_rLog1,y_rLog1,50000,0.01,w0);
%% 21. Predicciones en conjunto de test
yhat_rLog = salida_rLog(X_rLog2,w_rLog);
figure;
confusionchart(y_rLog2, yhat_rLog);
title('Matriz de confusión para regresión logística')
%% 22. Graficar vectores en dataset knn  
figure; dibuClases(X_knn,y_knn)
legend('clase 1', 'clase 0')
%% 23. Graficar nuevos vectores knn
figure; dibuClases(X_knn,y_knn)
hold on; scatter(Xnew_knn(:,1),Xnew_knn(:,2),'b*')
%% 25. Hallar predicciones para Xnew_knn
yhat_knn1 = salida_kNN(X_knn,y_knn,Xnew_knn,1);
yhat_knn2 = salida_kNN(X_knn,y_knn,Xnew_knn,2);
yhat_knn3 = salida_kNN(X_knn,y_knn,Xnew_knn,3);
%% 27. Graficar mapa de clasificación 1-NN
figure; 
dibuMapa_kNN(X_knn,y_knn,1)
%% 29. Leer data "voice" (dataset de Kaggle)
dataVoz = readmatrix('voice.csv');
Xvoz = dataVoz(:,1:end-1);
yvoz = dataVoz(:,end);
%% 30. Dividir los datos en train, val y test
Xvoz_train = [Xvoz(1:1108,:);Xvoz(1585:2692,:)];
yvoz_train = [yvoz(1:1108);yvoz(1585:2692)];
Xvoz_val = [Xvoz(1109:1346,:);Xvoz(2693:2930,:)];
yvoz_val = [yvoz(1109:1346);yvoz(2693:2930)];
Xvoz_test = [Xvoz(1347:1584,:);Xvoz(2931:end,:)];
yvoz_test = [yvoz(1347:1584);yvoz(2931:end)];
%% 32. validación
n=5;
errores = zeros(n,2);
for k=1:n
    yhat=salida_kNN(Xvoz_train,yvoz_train,Xvoz_val,k);
    errores(k,1)=k;
    errores(k,2)=calculaEC(yvoz_val,yhat);
end %De esto encontramos que el mejor valor es k=3
%% 34. Error de test
yhat_test=salida_kNN(Xvoz_train,yvoz_train,Xvoz_test,3);
error_test = calculaEC(yvoz_test,yhat_test);
%% 35. Matriz de confusión
cm = confusionmat(yvoz_test,yhat_test);
%% 36. Gráfico datos SVM
figure; dibuClases(X_svm,y_svm)
%% 37. Entrenar SVM
SVMModel = fitcsvm(X_svm,y_svm);
%% 38. Graficar vectores de soporte
vs = SVMModel.SupportVectors;
figure
plot(vs(:,1),vs(:,2),'ko','MarkerSize',9,'MarkerFaceColor',[0.5 0.5 0.5])
hold on
dibuClases(X_svm,y_svm)
%% 39. Calcular pendiente e intercepto
beta = SVMModel.Beta;
bias = SVMModel.Bias;
pendiente = -beta(1)/beta(2);
intercepto = -bias/beta(2);
%% 40. Graficar frontera de decisión
xini = min(X_svm(:,1)); xfin = max(X_svm(:,1));
plot([xini xfin],[pendiente*xini+intercepto pendiente*xfin+intercepto],'b') %frontera de decisión
%% 41. Límites del slab
%superior
par_sup=vs(1,:); x1_sup = par_sup(1);x2_sup = par_sup(2);
b_sup = x2_sup - pendiente*x1_sup;
%inferior
par_inf=vs(3,:); x1_inf = par_inf(1);x2_inf = par_inf(2);
b_inf = x2_inf - pendiente*x1_inf;
plot([xini xfin],[pendiente*xini+b_sup pendiente*xfin+b_sup],'--b')
plot([xini xfin],[pendiente*xini+b_inf pendiente*xfin+b_inf],'--b')
%% 42. Predicciones para nuevos datos
yhat_new = predict(SVMModel,Xnew_svm);
%% 43. Gráfico de nuevos datos
gscatter(Xnew_svm(:,1),Xnew_svm(:,2),yhat_new,'kk','*d')
%% 44. Gráfico de datos no separables linealmente
figure
dibuClases(X2_svm,y2_svm);hold on
%% 45. Gráfico de predicciones 1
h = 0.5; % Mesh grid step size
[x1grid,x2grid] = meshgrid(min(X2_svm(:,1)):h:max(X2_svm(:,1)),...
    min(X2_svm(:,2)):h:max(X2_svm(:,2)));
SVMModel1 = fitcsvm(X2_svm,y2_svm); %Kernel 1
[yhat1,scores1] = predict(SVMModel1,[x1grid(:),x2grid(:)]);
gscatter(x1grid(:),x2grid(:),yhat1,'by','..')
%% 46. Gráfico de predicciones 2 (con kernel)
SVMModel2 = fitcsvm(X2_svm,y2_svm,'KernelFunction','polynomial'); %Kernel 2
[yhat2,scores2] = predict(SVMModel2,[x1grid(:),x2grid(:)]);
figure
dibuClases(X2_svm,y2_svm);hold on
gscatter(x1grid(:),x2grid(:),yhat2,'by','..')
