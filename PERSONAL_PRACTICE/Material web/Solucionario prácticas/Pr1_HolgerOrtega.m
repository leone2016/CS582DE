clear; close all;clc
%% MACHINE LEARNING CONCEPTUAL - EDITORIAL ALPHA ----------------------
%% PRÁCTICA 1. INTRODUCCIÓN AL APRENDIZAJE AUTOMÁTICO
%% Por: Holger Ortega M.
%--------------------------------------------
%% 2. Cargue el archivo de datos
load('matricesPr1.mat')
%% 3. Cree una matriz A
A = zeros(100,21);
A(:,1) = (1:100)';
A(:,19:end) = 8*ones(100,3);
A(85,12) = -100;
%% 4. Cree una matriz E
E = [D',[B;C]];
%% 5. Obtenga F=AxE
F = A*E;
%% 6. ¿Cuál es el elemento F54,374 de la matriz F?
f = F(54,374);
%% 7-8. Cree una función miTriplicador(M,A) y pruébela con M y F
X_8 = miTriplicador(M,F);
%% 9. Suma de los elementos de X_8
sum4 = sum(sum(X_8));
%% 11. Pruebe extraerIguales(A,B) con F y G
X_11 = extraerIguales(F,G);
%% 12. Calcular suma de los elementos de X_11
suma5 = sum(sum(X_11));
%% 13. Calcular suma de elementos no cero de X_11
n_nocero = nnz(X_11);
%% 14. Xnum -> vector y
for i=1:4
    im = Xnum(i,:);
    im = reshape(im,5,4);
    figure; imshow(im);
end
%% 15. Armar una matriz X a partir de imágenes
im1=im1(:);im2=im2(:);im3=im3(:);
Xletras = [im1';im2';im3'];
%% 16. Suma de elementos en Xletras
sumas = sum(Xletras,2);
%% 17. Graficar vectores 2D y 3D
figure;scatter(X1(:,1),X1(:,2))
figure;scatter3(X2(:,1),X2(:,2),X2(:,3),'*g')
%% 18. Guardar en variable MATLAB los datos de carros
dataCarros=readmatrix('carros.xlsx');
%% 19. Matriz X de carros
Xcarros = dataCarros(:,1:3);
%% 20. Vector de salida de carros
ycarros = dataCarros(:,end);
%% 21. Graficar datos de carros
figure;
subplot(1,2,1);scatter3(Xcarros(:,1),Xcarros(:,2),Xcarros(:,3))
xlabel('Distancia');ylabel('Edad');zlabel('Cilindraje')
subplot(1,2,2);scatter3(Xcarros(:,1),Xcarros(:,2),Xcarros(:,3));view([0,0,1])
xlabel('Distancia');ylabel('Edad');
%% 22. Variable dependiente vs característica 1
figure; scatter(Xcarros(:,1),ycarros)
xlabel('Distancia recorrida');ylabel('Precio')