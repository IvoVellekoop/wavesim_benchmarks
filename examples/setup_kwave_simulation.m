function [Nt, Nt_extra, path, u_time] = setup_kwave_simulation( ...
    sim_size, ...
    wavelength, ...
    pixel_size, ...
    sources, ...
    permittivity, ...
    pseudo_propagation_distance, ...
    PMLSize, ...
    dimensions, ...
    use_gpu, ...
    filename, ...
    varargin ...
    )

if filename == "nargout"
    filename = false;
end

%% Convert all to double to properly preprocess python inputs. 
% Otherwise these inputs are formatted as single, 
% causing small but accumulating errors in the time array and 
% thus the source term (time-varying source that we use in our tests)
sim_size = double(sim_size);
wavelength = double(wavelength);
pixel_size = double(pixel_size);
sources = double(sources);
permittivity = double(permittivity);
pseudo_propagation_distance = double(pseudo_propagation_distance);

%% to get the full pathname to the root directory in the k-Wave Toolbox
% and add to path to be able to run this function from python
path = getkWavePath();
addpath(path);

%% Creating the k-space grid and defining the medium properties
% create the computational grid
ppw = wavelength / pixel_size;

if dimensions == 1
    % number of grid points in the x (row) direction
    Nx = round(sim_size / pixel_size);
    kgrid = kWaveGrid(Nx, pixel_size);
elseif dimensions == 2
    % number of grid points in the x (row) and y direction
    Nx = round(sim_size(1) / pixel_size);  % number of grid points in the x (row) direction
    Ny = round(sim_size(2) / pixel_size);  % number of grid points in the y direction
    kgrid = kWaveGrid(Nx, pixel_size, Ny, pixel_size);
elseif dimensions == 3
    % number of grid points in the x (row), y, and z direction
    Nx = round(sim_size(1) / pixel_size);  % number of grid points in the x (row) direction
    Ny = round(sim_size(2) / pixel_size);  % number of grid points in the y direction
    Nz = round(sim_size(3) / pixel_size);  % number of grid points in the z direction
    kgrid = kWaveGrid(Nx, pixel_size, Ny, pixel_size, Nz, pixel_size);
else
    error('Incorrect number of dimensions. Should be 1, 2, or 3.');
end

num_periods_record = 12;  % number of extra periods to record beyond steady state 
% (to get the Fourier transformed, frequency domain solution)
PPP = ppw / 0.3;  % points per period (default cfl = 0.3)

%% Optical parameters
medium.sound_speed = permittivity;    % [m/s]
medium.density = ones(size(permittivity));
min_speed = min(permittivity, [], "all");  % minimum speed (maximum refractive index) in the medium, which determines the dt and t_end
f0 = min_speed / wavelength;  % center frequency in Hz

%% Time parameters - need enough time for steady state and good temporal resolution
% Time to run the simulation for until steady state, based on the solution 
% travelling through the entire domain (once or twice) divided by the (minimum) speed
% of light in the medium
t_end = pseudo_propagation_distance / min_speed;  % in seconds (s)
dt = 1 / (f0 * PPP);  % time step in seconds (s)
if pseudo_propagation_distance == 0
    t_end = dt;
    Nt_extra = 0;
end
kgrid.makeTime(medium.sound_speed, [], t_end);
Nt = kgrid.Nt;  % get the default number of time steps

if pseudo_propagation_distance ~= 0
    % extra periods to run after steady state, to Fourier transform and get the
    % frequency domain solution
    t_extra = num_periods_record * PPP * dt;  % in seconds (s)
    Nt_extra = t_extra / dt;
    t_end = t_end + t_extra;  % in seconds (s)
    
    kgrid.makeTime(medium.sound_speed, [], t_end);
end

%% Define a point source at the center
% source.p_mask = zeros(Nx, 1);  % Initialize the pressure source
% source.p_mask(round(Nx/2)) = 1;  % Set the pressure at the center of the grid
source.p_mask = zeros(size(sources));  % Initialize the pressure source
source.p_mask(find(sources)) = 1;  % Set the pressure at the nonzeros of the grid

% Define a point source that is on at all times
source_mag = sources(find(sources));         % [Pa]
c_ref = 299792458; % speed of sound (light) in the reference medium
f_source = c_ref / wavelength;  % frequency of the source and the simulation as a whole. Always the same irrespective of the medium properties
source.p = source_mag * sin(2 * pi * f_source * kgrid.t_array);

%% create a Cartesian sensor mask
% sensor.mask = ones(Nx, 1);  % record entire domain
sensor.mask = ones(size(sources));  % record entire domain
sensor.record = {'p'};  % record the pressure
% % only record the extra time steps after steady state
% if pseudo_propagation_distance == 0
%     sensor.record_start_index = kgrid.Nt;
% else
%     sensor.record_start_index = kgrid.Nt - num_periods_record * ceil(PPP) + 1;
% end

%% Set DataCast to toggle using GPU
if use_gpu
    DataCast = 'gpuArray-single';
else
    DataCast = 'single';
end

%% Running the simulation
if dimensions == 1
    [~, u_time] = evalc("kspaceFirstOrder1D(kgrid, medium, source, sensor, 'PMLSize', PMLSize, 'PMLInside', false, 'DataCast', DataCast, 'PlotSim', false)");
    u_time = gather(u_time.p);
elseif dimensions == 2
    u_time = kspaceFirstOrder2D(kgrid, medium, source, sensor, 'PMLSize', PMLSize, 'PMLInside', false, 'DataCast', DataCast, 'PlotSim', false, 'SaveToDisk', filename);
    % u_time = kspaceFirstOrder2D(kgrid, medium, source, sensor, 'PMLSize', PMLSize, 'PMLInside', false, 'DataCast', DataCast, 'PlotSim', false);
    % u_time = gather(u_time.p);
elseif dimensions == 3
    kspaceFirstOrder3D(kgrid, medium, source, sensor, 'PMLSize', PMLSize, 'PMLInside', false, 'DataCast', DataCast, 'PlotSim', false, 'SaveToDisk', filename);
else
    error('Incorrect number of dimensions. Should be 1, 2, or 3.');
end
