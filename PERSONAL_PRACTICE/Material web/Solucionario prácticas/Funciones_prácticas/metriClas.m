function [] = metriClas(y,yhat)
Mc = confusionmat(y,yhat);
vp = Mc(2,2);
fp = Mc(1,2);
fn = Mc(2,1);
vn = Mc(1,1);

fprintf("MÉTRICAS DE RENDIMIENTO\nPARA ESTE CLASIFICADOR:")
fprintf("\n*Verdaderos positivos: %d", vp)
fprintf("\n*Falsos positivos: %d", fp)
fprintf("\n*Falsos negativos: %d", fn)
fprintf("\n*Verdaderos negativos: %d", vn)
fprintf("\n*Sensibilidad: %.4f", vp/(vp+fn))
fprintf("\n*Especificidad: %.4f", vn/(vn+fp))

