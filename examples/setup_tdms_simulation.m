function [Nt] = setup_tdms_simulation( ...
    sim_size, ...
    wavelength, ...
    pixel_size, ...
    sources, ...
    refractive_index, ...
    pseudo_propagation_distance, ...
    PMLSize, ...
    dimensions, ...
    use_gpu, ...
    filename, ...
    path, ...
    source_type, ...
    varargin ...
    )

%% Convert all to double to properly preprocess python inputs. 
% Otherwise these inputs are formatted as single, 
% causing small but accumulating errors in the time array and 
% thus the source term (time-varying source that we use in our tests)
sim_size = double(sim_size);
wavelength = double(wavelength);
pixel_size = double(pixel_size);
sources = double(sources);
refractive_index = double(refractive_index);
pseudo_propagation_distance = double(pseudo_propagation_distance);

%% to get the full pathname to the root tdms directory
% and add to path to be able to run this function from python
addpath(path);

%% Below, each section corresponds to a section in the TDMS documentation, and the comments indicate which section is being implemented.

%% Characteristic quantities
% These values are not read by iteratefdtd_matrix, but define
% characteristic scales for various quantities in the simulation.

% A characteristic wavelength from which we will derive other length-related input quantities,
% to pass to iteratefdtd_matrix and thus to tdms
lambda = wavelength;  % wavelength in meters (m)

%% Input flags to tdms executable

% Whether to use bandlimited interpolation over cubic interpolation
use_bli = 0;
% Whether to use the PSTD method over the FDTD method
use_pstd = 1;

%% 3.2.1 Grid

% Define the computational grid size, by giving the number of Yee cells along each coordinate axis.
% With J = 0, we define a 2D simulation rather than a 3D simulation.

if dimensions == 2
    % number of grid points in the x (row) and y direction
    I = round(sim_size(1) / pixel_size);  % number of grid points in the x (row) direction
    J = 0;  % number of grid points in the y direction
    K = round(sim_size(2) / pixel_size);  % number of grid points in the z direction
    dimension = "TE";  % TE mode
    % if sources(1, 1) == 0
    %     dimension = "TM";  % TM mode
    % end
elseif dimensions == 3
    % number of grid points in the x (row), y, and z direction
    I = round(sim_size(1) / pixel_size);  % number of grid points in the x (row) direction
    J = round(sim_size(2) / pixel_size);  % number of grid points in the y direction
    K = round(sim_size(3) / pixel_size);  % number of grid points in the z direction
    dimension = "3";  % 3D simulation
else
    error("Incorrect number of dimensions. Should be 2 (TE or TM mode), or 3.");
end

% multilayer = [];  % assumes homogeneous medium

epsr = 1.0;  % relative permittivity of the background medium (free space)

delta = struct();
delta.x = pixel_size;  % grid spacing in the x direction
delta.y = pixel_size;  % grid spacing in the y direction
delta.z = pixel_size;  % grid spacing in the z direction

%% 3.2.2 Source

% Whether we are using a compact source condition,
% https://github.com/UCL/TDMS/issues/259
compactsource = 1;

c_ref = 299792458; % speed of light in the reference medium
f_an = c_ref / wavelength;  % frequency of the source and the simulation as a whole. Always the same irrespective of the medium properties

% Define the planes where the incident waveforms are introduced.
% The variable interface has 6 members; I0, I1, J0, J1, K0, and K1, which are 1x2 vectors.
% The {I,J,K} indicates which coordinate direction {x,y,z} (respectively) the plane is perpendicular to.
% The {0,1} indicate which plane appears {earlier,later} in the computational grid.
% For each plane, the first entry is the constant {x,y,z} index of all Yee cells within the plane.
% The second entry is a boolean indicating whether or not an incident field is to be introduced at that particular plane.
interface.I0 = [5 0];   % Plane containing Yee cells w/ index of the form (5, j, k), at which NO incident field is applied.
interface.I1 = [I-5 0];
interface.J0 = [5 0];
interface.J1 = [J-5 0];
interface.K0 = [10 1];  % Plane containing Yee cells w/ index of the form (i, j, 10), at which an incident field is applied.
interface.K1 = [K-5 0];

efname = source_type;  % name of m-file which describes the incident electric field

% Generate plane wave source file
fid_s = fopen(efname + ".m", 'w');

fprintf(fid_s, 'function [E] = %s(X,Y,Z)\n', efname);
fprintf(fid_s, '%% Auto-generated TDMS plane wave source file\n');
fprintf(fid_s, '%% Plane wave source with uniform amplitude\n');
fprintf(fid_s, '%% Sets up a plane-wave electric field propagating in the z-direction\n');
fprintf(fid_s, '%%\n');
fprintf(fid_s, '%% Inputs: X, Y, Z - coordinate grids from ndgrid\n');
fprintf(fid_s, '%% Output: E - 1x3 cell array with E field components\n\n');

fprintf(fid_s, '[y1, z1] = size(X);\n');
fprintf(fid_s, 'E = cell(1, 3);\n');
fprintf(fid_s, 'E{1} = zeros(y1, z1);\n');  % Ex = 0
fprintf(fid_s, 'E{2} = ones(y1, z1);\n');   % Ey = 1 (uniform amplitude, y-polarized)
fprintf(fid_s, 'E{3} = zeros(y1, z1);\n');  % Ez = 0

fclose(fid_s);

fprintf('Generated source file: %s.m\n', efname);

% The index of the Yee cell which fixes the origin of the Cartesian coordinate system of the grid.
% The incident field is defined relative to this coordinate system.
illorigin = [floor(I/2) floor(J/2) floor(K/2)];  % origin at the center of the grid

% Sets the z-coordinate for the origin of the illorigin cell.
z_launch = 0;

% Spectral width of the modulating pulse of the incident field, in metres
wavelengthwidth = 120e-9;

%% 3.2.3 Simulation Type

% Specifies the type of source being used ("steadystate" or "pulsed"). See section 3.2.3 of the
% documentation PDF.
sourcemode = "pulsed";

% Defines the run mode of the simulation, if being run from MATLAB.
% If tdms is being run at the command-line, these values are ignored.
% "analyse" : Sub-results can be saved using the statements in outputs_array
% "complete": Only final results will be saved
runmode = "complete";

%% 3.2.4 FDTD-specific

speed = c_ref ./ refractive_index;  % speed of light in the medium, which is used to determine the dt and t_end
min_speed = max(speed, [], "all");  % minimum speed (maximum refractive index) in the medium, which determines the dt and t_end
% f0 = min_speed / wavelength;  % center frequency in Hz

% Courant time step
dt = 2/sqrt(2)/pi*delta.x/(3e8/1.35)*.95;

% Time to run the simulation for until steady state, based on the solution 
% travelling through the entire domain twice divided by the (minimum) speed
% of light in the medium
t_end = pseudo_propagation_distance / min_speed;  % in seconds (s)

Nt = ceil(t_end / dt);  % number of time steps

%% 3.2.5 Output

% % Not used as run mode = "complete".
% % If running TDMS from MATLAB, variables can be extracted from individual timesteps via these commands
% outputs_array = {};

% % Boolean indicating whether to extract phasors in the volume of the grid
% exphasorsvolume = 0;

% % Boolean indicating whether to extract phasors over a user-defined surface
% exphasorssurface = 0;

% % Specifies the user-defined surface to extract phasors over.
% % phasorsurface has the form [I0 I1 J0 J1 K0 K1], which defines the
% % extremes of a cuboid, whose surface will have phasors extracted over.
% % These quantities are in the interior coordinate system.
% phasorsurface = [5 I-5 1 1 20 K-5];

% % Whether to extract detector signals that have been acquired during the
% % simulation.
% exdetintegral = 0;

%% 3.2.6 PML

Dxl = PMLSize(1);  % thickness of the PML in the x direction
Dxu = PMLSize(1);  % thickness of the PML in the x direction
if dimensions == 2
    Dyl = 0;  % thickness of the PML in the y direction
    Dyu = 0;  % thickness of the PML in the y direction
    Dzl = PMLSize(2);  % thickness of the PML in the z direction
    Dzu = PMLSize(2);  % thickness of the PML in the z direction
elseif dimensions == 3
    Dyl = PMLSize(2);  % thickness of the PML in the y direction
    Dyu = PMLSize(2);  % thickness of the PML in the y direction
    Dzl = PMLSize(3);  % thickness of the PML in the z direction
    Dzu = PMLSize(3);  % thickness of the PML in the z direction
else
    error("Incorrect number of dimensions. Should be 2 (TE or TM mode), or 3.");
end

%% Create a MATLAB script file with the simulation parameters

% Open file for writing. Add .mat to filename
input_filename = filename + "_parameters.m";
fid = fopen(input_filename, 'w');

% Write the script content
fprintf(fid, '%% Auto-generated TDMS input file\n');
fprintf(fid, '%% Generated parameters:\n');
fprintf(fid, '%% Wavelength: %.2f nm, Grid: (%d,%d,%d), Timesteps: %d\n\n', ...
    lambda*1e9, I, J, K, Nt);

fprintf(fid, '%% Characteristic quantities\n');
fprintf(fid, 'lambda = %.15e;\n\n', lambda);

fprintf(fid, '%% Input flags to tdms executable\n');
fprintf(fid, 'use_bli = %d;\n', use_bli);
fprintf(fid, 'use_pstd = %d;\n\n', use_pstd);

fprintf(fid, '%% 3.2.1 Grid\n');
fprintf(fid, 'dimension = ''%s'';\n', dimension);
fprintf(fid, 'I = %d;\n', I);
fprintf(fid, 'J = %d;\n', J);
fprintf(fid, 'K = %d;\n\n', K);

fprintf(fid, 'multilayer = [];\n\n');  % assumes homogeneous medium
fprintf(fid, 'epsr = %.15e;\n\n', epsr);
fprintf(fid, 'mur = 1;\n\n');  % Relative permeability of the layers

fprintf(fid, 'delta = struct();\n');
fprintf(fid, 'delta.x = %.15e;\n', delta.x);
fprintf(fid, 'delta.y = %.15e;\n', delta.y);
fprintf(fid, 'delta.z = %.15e;\n\n', delta.z);

fprintf(fid, '%% 3.2.2 Source\n');
fprintf(fid, 'compactsource = %d;\n', compactsource);
% fprintf(fid, 'f_an = asin(2*pi/lambda*2.997924580105029e+08*dt/2)/(pi*dt);\n\n');
fprintf(fid, 'f_an = %.15e;\n\n', f_an);

fprintf(fid, 'interface = struct();\n');
fprintf(fid, 'interface.I0 = [%d %d];\n', interface.I0);
fprintf(fid, 'interface.I1 = [%d %d];\n', interface.I1);
fprintf(fid, 'interface.J0 = [%d %d];\n', interface.J0);
fprintf(fid, 'interface.J1 = [%d %d];\n', interface.J1);
fprintf(fid, 'interface.K0 = [%d %d];\n', interface.K0);
fprintf(fid, 'interface.K1 = [%d %d];\n\n', interface.K1);

fprintf(fid, 'efname = ''%s'';\n\n', efname);
fprintf(fid, 'hfname = '''';\n\n');

fprintf(fid, 'illorigin = [%d %d %d];\n\n', illorigin);
fprintf(fid, 'z_launch = %.15e;\n\n', z_launch);

fprintf(fid, 'wavelengthwidth = %.15e;\n\n', wavelengthwidth);

fprintf(fid, '%% 3.2.3 Simulation Type\n');
fprintf(fid, 'sourcemode = ''%s'';\n', sourcemode);
fprintf(fid, 'runmode = ''%s'';\n\n', runmode);

fprintf(fid, '%% 3.2.4 FDTD specific\n');
% fprintf(fid, 'dt = 2/sqrt(2)/pi*delta.x/(3e8/1.35)*0.95;\n');
fprintf(fid, 'dt = %.15e;\n', dt);
fprintf(fid, 'Nt = %d;\n\n', Nt);

fprintf(fid, '%% 3.2.5 Output\n');
fprintf(fid, 'outputs_array = {};\n');
fprintf(fid, 'exphasorsvolume = 0;\n');
fprintf(fid, 'exphasorssurface = 0;\n');
fprintf(fid, 'phasorsurface = [5 I-5 1 1 20 K-5];\n');
fprintf(fid, 'exdetintegral = 0;\n\n');

fprintf(fid, '%% 3.2.6 PML\n');
fprintf(fid, 'n = 4;\n');
fprintf(fid, 'R0 = 1e-7;\n');
fprintf(fid, 'kappa_max = 1;\n\n');

fprintf(fid, 'Dxl = %.15e;\n', Dxl);
fprintf(fid, 'Dxu = %.15e;\n', Dxu);
fprintf(fid, 'Dyl = %.15e;\n', Dyl);
fprintf(fid, 'Dyu = %.15e;\n', Dyu);
fprintf(fid, 'Dzl = %.15e;\n', Dzl);
fprintf(fid, 'Dzu = %.15e;\n\n', Dzu);

fprintf(fid, '%% Print configuration\n');
fprintf(fid, 'fprintf(''\\n========== SIMULATION CONFIGURATION ==========\\n'');\n');
fprintf(fid, 'fprintf(''Wavelength:        %%.2f nm\\n'', lambda*1e9);\n');
fprintf(fid, 'fprintf(''Grid size (I,J,K): (%%d, %%d, %%d)\\n'', I, J, K);\n');
fprintf(fid, 'fprintf(''Cell size:         %%.2f nm\\n'', delta.x*1e9);\n');
fprintf(fid, 'fprintf(''Timesteps:         %%d\\n'', Nt);\n');
fprintf(fid, 'fprintf(''PML thickness:     %%d cells\\n'', Dxl);\n');
fprintf(fid, 'fprintf(''Use PSTD:          %%d\\n'', use_pstd);\n');
fprintf(fid, 'fprintf(''============================================\\n\\n'');\n');

fclose(fid);

fprintf('Generated input script: %s\n', input_filename);
fprintf('========== SIMULATION CONFIGURATION ==========\n');
fprintf('Wavelength:        %.2f um\n', lambda*1e6);
fprintf('Grid size (I,J,K): (%d, %d, %d)\n', I, J, K);
fprintf('Cell size:         %.2f nm\n', lambda/4*1e9);
fprintf('Timesteps:         %d\n', Nt);
fprintf('PML thickness:     %d cells\n', PMLSize(1));
fprintf('Use PSTD:          %d\n', use_pstd);
fprintf('============================================\n\n');

%% Material Specification

[material_matrix, composition_matrix] = generate_material_matrices( ...
    refractive_index, ...
    dimensions ...
    );

    function [material_matrix, composition_matrix] = generate_material_matrices( ...
        refractive_index, ...
        dimensions ...
        )
        % Generate material_matrix and composition_matrix for TDMS
        % 
        % Inputs:
        %   refractive_index - 2D or 3D array of refractive index values
        %   dimensions - 2 or 3 (dimensionality of simulation)
        %
        % Outputs:
        %   material_matrix - array with material IDs at each grid point
        %   composition_matrix - array with volume fractions for each material

        % Convert to double
        refractive_index = double(refractive_index);

        % Get unique refractive indices (these define our materials)
        unique_indices = unique(refractive_index(:));
        num_materials = length(unique_indices);

        % Create material ID mapping
        material_map = containers.Map(unique_indices, 1:num_materials);

        % Initialize material_matrix with material IDs
        if dimensions == 2
            material_matrix = zeros(size(refractive_index, 1), 1, size(refractive_index, 2));
            for idx = 1:length(unique_indices)
                mask = (refractive_index == unique_indices(idx));
                material_matrix(mask) = idx;
            end
        elseif dimensions == 3
            material_matrix = zeros(size(refractive_index));
            for idx = 1:length(unique_indices)
                mask = (refractive_index == unique_indices(idx));
                material_matrix(mask) = idx;
            end
        else
            error("Incorrect number of dimensions. Should be 2 or 3.");
        end

        % Initialize composition_matrix: for each voxel, store volume fraction of each material
        if dimensions == 2
            composition_matrix = zeros([size(refractive_index, 1), 1, size(refractive_index, 2), num_materials]);
            for voxel_idx = 1:numel(refractive_index)
                mat_id = material_matrix(voxel_idx);
                composition_matrix(voxel_idx, mat_id) = 1.0;  % 100% of primary material
            end
        elseif dimensions == 3
            composition_matrix = zeros([size(refractive_index), num_materials]);
            for voxel_idx = 1:numel(refractive_index)
                mat_id = material_matrix(voxel_idx);
                composition_matrix(voxel_idx, mat_id) = 1.0;  % 100% of primary material
            end
        end

        fprintf('Number of materials: %d\n', num_materials);
        fprintf('Material refractive indices: ');
        fprintf('%.4f ', unique_indices);
        fprintf('\n');

    end

material_file = filename + "_material.mat";
save(material_file, 'material_matrix', 'composition_matrix', '-v7.3');
fprintf('Saved material_file: %s\n', material_file);

%% Setup input using input file
% Create struct with exi and eyi fields for time-domain illumination
% Dimensions: (I+Dxl+Dxu+1) x (J+Dyl+Dyu+1) x Nt

% Calculate full grid dimensions including PML
I_full = I + Dxl + Dxu;
J_full = J + Dyl + Dyu;
K_full = K + Dzl + Dzu;

% For pulsed illumination, these can be empty or contain time-domain fields
if isempty(sources)
    % Empty fields for plane wave excitation
    exi = [];
    eyi = [];
else
    % If sources are provided, reshape to required dimensions
    % Sources should be time-domain field data: (I_full) x (J_full) x Nt
    if dimensions == 2
        % For 2D: reshape to (I_full) x (1) x (K_full) x (Nt)
        exi = sources;%reshape(sources, I_full, 1, K_full, Nt);
        eyi = [];
    elseif dimensions == 3
        % For 3D: reshape to (I_full) x (J_full) x (K_full) x (Nt)
        exi = sources;%reshape(sources, I_full, J_full, K_full, Nt);
        eyi = [];
    end
end

ill_file = strcat(filename,'_source.mat');
save(ill_file, 'exi', 'eyi', '-v7.3');
fprintf('Saved source file: %s\n', ill_file);

fprintf('========== SETTING UP SIMULATIONS ==========\n');
fprintf('Creating TDMS input files...\n');

% Pass the input file to iteratefdtd_matrix
filename = filename + ".mat";
iteratefdtd_matrix(input_filename, 'filesetup', filename, material_file, ill_file);

fprintf('Simulation input: %s\n', filename);
fprintf('==========================================\n\n');

end
