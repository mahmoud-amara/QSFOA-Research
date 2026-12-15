% Runs the ORIGINAL, unmodified SFOA.m / Get_Functions_details.m
addpath('shadow');                       % shadows rand/randperm
addpath('../..');  % original code
global RS RP
fid = fopen('stream.bin','r'); RS = fread(fid, Inf, 'double'); fclose(fid);
fid = fopen('points.bin','r'); U = reshape(fread(fid, Inf, 'double'), 30, 300)'; fclose(fid);
Npop = str2double(getenv('NPOP')); Max_it = str2double(getenv('MAXIT'));
funcs = strsplit(getenv('FUNCS'), ',');
for q = 1:numel(funcs)
  F = funcs{q};
  [lb,ub,nD,fobj] = Get_Functions_details(F);
  % ---- function-value test on 300 points (150 inside bounds, 150 in a wider box)
  RP = 0; vals = zeros(300,1);
  for p = 1:300
    u = U(p,1:nD);
    if p <= 150, x = lb + u.*(ub-lb); else, x = (lb-(ub-lb)/2) + u.*(2*(ub-lb)); end
    vals(p) = fobj(x);
  end
  dlmwrite(['out/' F '_vals_oct.txt'], vals, 'precision', '%.17g');
  % ---- full SFOA run
  RP = 0;
  tic; [xpos,fval,Curve] = SFOA(Npop,Max_it,lb,ub,nD,fobj); t = toc;
  dlmwrite(['out/' F '_curve_oct.txt'], Curve(:), 'precision', '%.17g');
  dlmwrite(['out/' F '_x_oct.txt'], xpos(:), 'precision', '%.17g');
  dlmwrite(['out/' F '_meta_oct.txt'], [fval; RP], 'precision', '%.17g');
  printf('%s done  fval=%.6g  draws=%d  (%.1fs)\n', F, fval, RP, t);
end
