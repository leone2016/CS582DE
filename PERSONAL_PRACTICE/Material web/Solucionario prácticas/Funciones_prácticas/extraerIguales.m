function X = extraerIguales(A,B)
if ~isequal(size(A),size(B))
    fprintf(['ERROR: Las dimensiones ' ...
        'de las matrices son ' ...
        'inconsistentes!\n']);
    return
end
C=A-B;
indexes = C~=0;
A=A(:);
A(indexes)=0;
X=reshape(A,size(B));

