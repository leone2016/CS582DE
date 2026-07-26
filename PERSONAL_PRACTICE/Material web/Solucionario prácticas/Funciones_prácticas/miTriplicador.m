function X = miTriplicador(M,A)
if ~isequal(size(M),size(A))
    fprintf(['¡Las dimensiones' ...
        'de las matrices son' ...
        'inconsistentes!\n']);
    return
end
X = A + 2*(M.*A);

