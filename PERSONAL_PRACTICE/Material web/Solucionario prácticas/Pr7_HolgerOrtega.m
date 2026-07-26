clc; clear; close all
%% MACHINE LEARNING CONCEPTUAL - EDITORIAL ALPHA ----------------------
%% PRÁCTICA 7. REDES NEURONALES
%% Por: Holger Ortega M.
%--------------------------------------------
%% 2. Cargar datos
load('matricesPr7.mat')
%% 4. Probar función con 3 vectores 
X1=[1,0,1;-2,3,1;5,-5,4];
yhat1=salidaRN(X1,W1,W2);
%% 5. Generación vector de etiquetas verdaderas dig
%visualizar digitos
for i=1:25
    imagen=reshape(X_dig(i,:),20,20);
    subplot(5,5,i)
    imshow(imagen)
end
% crear y_dig
y_dig=[1 6 4 7 7 9 8 3 6 1 10 7 4 4 9 6 6 8 8 5 1 2 8 10 4];
y_dig=y_dig';
%% 6. Predicciones sobre X_dig
yhat_dig = salidaRN(X_dig, W1_dig, W2_dig);
%% 7. Visualizar matriz de confusión
figure; confusionchart(y_dig,yhat_dig);
%% 9. Leer data
dataCancer = readmatrix('dataCancer.xlsx');
%% 10. Relleno missing data
dataCancer2 = fillmissing(dataCancer, 'knn');
%% 11. Creación X y y
Xcancer = dataCancer2(:,1:end-1);
ycancer = dataCancer2(:, end)/2;
%% 12. Dividir en train (489 ej.), val (105 ej) y test (105 ej) 
Xcancer_train = Xcancer(1:489,:);
ycancer_train = ycancer(1:489,:);
Xcancer_val = Xcancer(490:594,:);
ycancer_val = ycancer(490:594,:);
Xcancer_test = Xcancer(595:end,:);
ycancer_test = ycancer(595:end,:);
%% 14. Paso de validación
n_clases = 2;
fila =0;
for hidden_layer_size = 2:3
    for lambda = 0:0.5:1
        for maxIter = 17:19
            fila = fila+1;
            % Registrar los valores de los parámetros para esta iteración
            tabla_err(fila,1) = hidden_layer_size;
            tabla_err(fila,2) = lambda;
            tabla_err(fila,3) = maxIter;
            % Entrenar la red
            pesos = aprendizRN(Xcancer_train,ycancer_train,n_clases,hidden_layer_size,lambda,maxIter);
            %Recover the matrices of parameters
            W1 = pesos{1};
            W2 = pesos{2};
            % Validation
            yhat_val = salidaRN(Xcancer_val,W1, W2);
            %Guardar en matriz:-hidden--lambda--maxIter--e_val-
            mc = confusionmat(ycancer_val,yhat_val);
            tfn = mc(2,1) / (mc(2,1) + mc(2,2));
            tfp = mc(1,2) / (mc(1,2) + mc(1,1));
            tabla_err(fila,4) = tfn;
            tabla_err(fila,5) = tfp;
            tabla_err(fila,6) = tfp + tfn;
        end
    end
end
%% 15. Selección de parámetros "óptimos"
[c, i] = min(tabla_err(:,6));
hls_opt=tabla_err(i,1);
lambda_opt=tabla_err(i,2);
maxIter_opt=tabla_err(i,3);
%% 16. Entrenar la red con los parámetros óptimos encontrados
pesos_opt = aprendizRN(Xcancer_train, ycancer_train, n_clases, hls_opt, lambda_opt, maxIter_opt);
W1_opt = pesos_opt{1};
W2_opt = pesos_opt{2};
%% 17. Realizar predicciones sobre el conjunto de prueba
yhat_test = salidaRN(Xcancer_test, W1_opt, W2_opt);
%% 18. Calcular la matriz de confusión para el conjunto de prueba
err_test = calculaEC(ycancer_test, yhat_test);
figure;confusionchart(ycancer_test, yhat_test);
%% 19. Cargar dataset Iris y crear vector de etiquetas numéricas
load fisheriris
m = length(species);
y_iris = zeros(m,1);
for i = 1:m
    switch species{i}
        case 'setosa'
            y_iris(i) = 1;
        case 'versicolor'
            y_iris(i) = 2;
        case 'virginica'
            y_iris(i) = 3;
    end
end
%% 21. Crear matriz de clases iris
Ybin_iris = y2Ybin(y_iris);
%% 27. Calcular predicciones para nuevas flores
Xnew_iris = [5.1 3.5 1.4 2.2
    6.2 3.1 5.3 1.9
    5.1 3.1 1.3 2.1
    4.3 3.0 1.4 0.4
    4.9 3.4 1.7 0.5];
RN = red_iris.Network;
A3 = RN(Xnew_iris');