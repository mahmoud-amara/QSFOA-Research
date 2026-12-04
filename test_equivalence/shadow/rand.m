function r = rand(varargin)
  % TEST SHADOW: replay values from a shared stream (column-major fill, like MATLAB)
  global RS RP
  if nargin == 0, m = 1; n = 1; else, m = varargin{1}; n = varargin{2}; end
  cnt = m*n;
  if RP + cnt > numel(RS), error('random stream exhausted'); end
  r = reshape(RS(RP+1:RP+cnt), m, n);
  RP = RP + cnt;
end
