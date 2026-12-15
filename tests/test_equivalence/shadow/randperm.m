function p = randperm(n, k)
  % TEST SHADOW: permutation = stable sort order of n replayed uniforms
  u = rand(1, n);
  [~, p] = sort(u);
  if nargin > 1, p = p(1:k); end
end
