% setup_tdms_simulation_v4_freespace
function [Nt, efname] = setup_tdms_simulation( ...
    sim_size, ...
    wavelength, ...
    pixel_size, ...
    refractive_index, ...
    pseudo_propagation_distance, ...
    PMLSize, ...
    dimensions, ...
    filename, ...
    path, ...
    varargin ...
    )

%% Convert all to double to properly preprocess python inputs.
% Otherwise these inputs are formatted as single, causing small but accumulating errors
sim_size = double(sim_size);
wavelength = double(wavelength);
pixel_size = double(pixel_size);
refractive_index = double(refractive_index);
pseudo_propagation_distance = double(pseudo_propagation_distance);

c_ref = 299792458; % speed of light in the reference medium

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

%% Create a MATLAB script file with the simulation parameters

% Open file for writing. Add .mat to filename
input_filename = filename + "_parameters.m";
fid = fopen(input_filename, 'w');

% Write the script content
fprintf(fid, '%% Auto-generated TDMS input file\n');
fprintf(fid, '%% Characteristic quantities\n');
fprintf(fid, 'lambda = %.15e;\n\n', lambda);
fclose(fid);

%% Input flags to tdms executable

% Whether to use bandlimited interpolation over cubic interpolation
use_bli = 0;
% Whether to use the PSTD method over the FDTD method
use_pstd = 1;

fid = fopen(input_filename, 'a');
fprintf(fid, '%% Input flags to tdms executable\n');
fprintf(fid, 'use_bli = %d;\n', use_bli);
fprintf(fid, 'use_pstd = %d;\n\n', use_pstd);
fclose(fid);

%% 3.2.1 Grid

% Define the computational grid size, by giving the number of Yee cells along each coordinate axis.
% With J = 0, we define a 2D simulation rather than a 3D simulation.

if dimensions == 2
    % number of grid points in the x (row) and y direction
    I = round(sim_size(1) / pixel_size);  % number of grid points in the x (row) direction
    J = 0;  % number of grid points in the y direction
    K = round(sim_size(3) / pixel_size);  % number of grid points in the z direction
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

fid = fopen(input_filename, 'a');
fprintf(fid, '%% 3.2.1 Grid\n');
fprintf(fid, 'dimension = ''%s'';\n', dimension);
fprintf(fid, 'I = %d;\n', I);
fprintf(fid, 'J = %d;\n', J);
fprintf(fid, 'K = %d;\n\n', K);
fclose(fid);

% multilayer = [];  % assumes homogeneous medium
epsr = min(refractive_index, [], "all")^2;  % relative permittivity of the background medium (free space)
% mur = 1;  % Relative permeability of the layers

fid = fopen(input_filename, 'a');
fprintf(fid, 'multilayer = [];\n\n');  % assumes homogeneous medium
fprintf(fid, 'epsr = %.15e;\n\n', epsr);
fprintf(fid, 'mur = 1;\n\n');  % Relative permeability of the layers
fclose(fid);

% Pixel size
delta = struct();
delta.x = pixel_size;  % grid spacing in the x direction
delta.y = pixel_size;  % grid spacing in the y direction
delta.z = pixel_size;  % grid spacing in the z direction

fid = fopen(input_filename, 'a');
fprintf(fid, 'delta = struct();\n');
fprintf(fid, 'delta.x = %.15e;\n', delta.x);
fprintf(fid, 'delta.y = %.15e;\n', delta.y);
fprintf(fid, 'delta.z = %.15e;\n\n', delta.z);
fclose(fid);

%% 3.2.4 FDTD-specific
% % This section appears first as we will be setting f_an in 3.2.2 based on
% % the simulation timestep interval.

speed = c_ref ./ refractive_index;  % speed of light in the medium, which is used to determine the dt and t_end
min_speed = min(speed, [], "all");  % minimum speed (maximum refractive index) in the medium, which determines the dt and t_end

% Time to run the simulation for until steady state, based on the solution
% travelling through the entire domain twice divided by the (minimum) speed
% of light in the medium
t_end = pseudo_propagation_distance / min_speed;  % in seconds (s)

% Courant time step
if dimensions == 2 || J == 0  % Thus if 'TE'or 'TM' mode in 2D, or 3D with 2nd dimension J==0
    dt = 2/pi * 1/(sqrt(1/delta.x^2 + 1/delta.z^2)*(min_speed))*.95;
elseif dimensions == 3
    dt = 2/pi * 1/(sqrt(1/delta.x^2 + 1/delta.y^2 + 1/delta.z^2)*(min_speed))*.95;
else
    error("Incorrect number of dimensions. Should be 2 (TE or TM mode), or 3.");
end

% Number of time steps to perform
Nt = ceil(t_end / dt);  % number of time steps

fid = fopen(input_filename, 'a');
fprintf(fid, '%% 3.2.4 FDTD specific\n');
% fprintf(fid, 'dt = 2/sqrt(2)/pi*delta.x/(3e8/1.35)*0.95;\n');
fprintf(fid, 'dt = %.15e;\n', dt);
fprintf(fid, 'Nt = %d;\n\n', Nt);
fclose(fid);

%% 3.2.2 Source

% Whether we are using a compact source condition,
% https://github.com/UCL/TDMS/issues/259
compactsource = 1;

% Frequency in Hertz of the incident EM field
f_an = c_ref / wavelength;  % frequency of the source and the simulation as a whole. Always the same irrespective of the medium properties

fid = fopen(input_filename, 'a');
fprintf(fid, '%% 3.2.2 Source\n');
fprintf(fid, 'compactsource = %d;\n', compactsource);
% fprintf(fid, 'f_an = asin(2*pi/lambda*2.997924580105029e+08*dt/2)/(pi*dt);\n\n');
fprintf(fid, 'f_an = %.15e;\n\n', f_an);
fclose(fid);

% Define the planes where the incident waveforms are introduced.
% The variable interface has 6 members; I0, I1, J0, J1, K0, and K1, which are 1x2 vectors.
% The {I,J,K} indicates which coordinate direction {x,y,z} (respectively)
% the plane is perpendicular to.
% The {0,1} indicate which plane appears {earlier,later} in the computational grid.
% For each plane, the first entry is the constant {x,y,z} index of all Yee
% cells within the plane.
% The second entry is a boolean indicating whether or not an incident field is to be
% introduced at that particular plane.

% Example
% interface.I0 = [5 0];   % Plane containing Yee cells w/ index of the form (5, j, k), at which NO incident field is applied.
% interface.I1 = [I-5 0];
% interface.J0 = [5 0];
% interface.J1 = [J-5 0];
% interface.K0 = [10 1];  % Plane containing Yee cells w/ index of the form (i, j, 10), at which an incident field is applied.
% interface.K1 = [K-5 0];

interface.I0 = [0 0];
interface.I1 = [I 0];
interface.J0 = [0 0];
interface.J1 = [J 0];
interface.K0 = [0 1];
interface.K1 = [K 0];

fid = fopen(input_filename, 'a');
fprintf(fid, 'interface = struct();\n');
fprintf(fid, 'interface.I0 = [%d %d];\n', interface.I0);
fprintf(fid, 'interface.I1 = [%d %d];\n', interface.I1);
fprintf(fid, 'interface.J0 = [%d %d];\n', interface.J0);
fprintf(fid, 'interface.J1 = [%d %d];\n', interface.J1);
fprintf(fid, 'interface.K0 = [%d %d];\n', interface.K0);
fprintf(fid, 'interface.K1 = [%d %d];\n\n', interface.K1);
fclose(fid);

% Function names (present in the MATLAB path) to use to generate the source-field on the incident planes.
% Whether one, both, or neither name should be provided depends on the manner in which you choose to define the 
% source terms; through compactsource and a callable function, or a time-domain field in a pre-made .mat file.

% name of m-file which describes the incident electric field
efname = 'plane_wave';  % 'efield_gauss_base';

% Generate plane wave source file
fid_s = fopen(efname + ".m", 'w');

fprintf(fid_s, 'function [E] = %s(X,Y,Z)\n', efname);
fprintf(fid_s, '%% Auto-generated TDMS plane wave source file\n');
fprintf(fid_s, '%% Plane wave source with uniform amplitude\n');
fprintf(fid_s, '%% Sets up a plane-wave electric field in the yz plane, propagating in the x-direction, polarized in the y-direction, over the spatial grid X, Y, Z\n');
fprintf(fid_s, '%%\n');
fprintf(fid_s, '%% Inputs: X, Y, Z - Vectors defining the coordinate grid, output of ndgrid(x, y, z)\n');
fprintf(fid_s, '%% Output: E - 1x3 cell array with E field components\n\n');

fprintf(fid_s, '%% Preallocate storage\n');
fprintf(fid_s, '[y1, z1] = size(X);\n');
fprintf(fid_s, 'E = cell(1, 3);\n\n');

fprintf(fid_s, '%% Compute field\n');
fprintf(fid_s, 'E{1} = zeros(y1, z1);\n');  % Ex = 0
fprintf(fid_s, 'E{2} = ones(y1, z1);\n');   % Ey = 1 (uniform amplitude, y-polarized)
fprintf(fid_s, 'E{3} = zeros(y1, z1);\n');  % Ez = 0

fclose(fid_s);
%
fprintf('Generated source file: %s.m\n', efname);

fid = fopen(input_filename, 'a');
fprintf(fid, 'efname = ''%s'';\n\n', efname);
fprintf(fid, 'hfname = '''';\n\n');
fclose(fid);

% The index of the Yee cell which fixes the origin of the Cartesian coordinate system of the grid.
% The incident field is defined relative to this coordinate system.
illorigin = [floor(I/2) floor(J/2) floor(K/2)];  % origin at the center of the grid

% Sets the z-coordinate for the origin of the illorigin cell.
z_launch = 0;

% Spectral width of the modulating pulse of the incident field, in metres
wavelengthwidth = 120e-9;

fid = fopen(input_filename, 'a');
fprintf(fid, 'illorigin = [%d %d %d];\n\n', illorigin);
fprintf(fid, 'z_launch = %.15e;\n\n', z_launch);
fprintf(fid, 'wavelengthwidth = %.15e;\n\n', wavelengthwidth);
fclose(fid);

%% 3.2.3 Simulation Type

% Specifies the type of source being used ("steadystate" or "pulsed"). See section 3.2.3 of the
% documentation PDF.
sourcemode = "pulsed";

% Defines the run mode of the simulation, if being run from MATLAB.
% If tdms is being run at the command-line, these values are ignored.
% "analyse" : Sub-results can be saved using the statements in outputs_array
% "complete": Only final results will be saved
runmode = "complete";

fid = fopen(input_filename, 'a');
fprintf(fid, '%% 3.2.3 Simulation Type\n');
fprintf(fid, 'sourcemode = ''%s'';\n', sourcemode);
fprintf(fid, 'runmode = ''%s'';\n\n', runmode);
fclose(fid);

%% 3.2.5 Output

% % Not used as run mode = "complete".
fid = fopen(input_filename, 'a');
fprintf(fid, '%% 3.2.5 Output\n');

% % If running TDMS from MATLAB, variables can be extracted from individual timesteps via these commands
fprintf(fid, 'outputs_array = {};\n');
% % Boolean indicating whether to extract phasors in the volume of the grid
fprintf(fid, 'exphasorsvolume = 1;\n');

% % Boolean indicating whether to extract phasors over a user-defined surface
fprintf(fid, 'exphasorssurface = 0;\n');

% % Specifies the user-defined surface to extract phasors over.
% % phasorsurface has the form [I0 I1 J0 J1 K0 K1], which defines the
% % extremes of a cuboid, whose surface will have phasors extracted over.
% % These quantities are in the interior coordinate system.
% e.g., phasorsurface = [5 I-5 1 1 20 K-5];
fprintf(fid, 'phasorsurface = [0 I 0 J 0 K];\n');

% % Whether to extract detector signals that have been acquired during the simulation.
fprintf(fid, 'exdetintegral = 0;\n\n');
fclose(fid);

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

fid = fopen(input_filename, 'a');
fprintf(fid, '%% 3.2.6 PML\n');

% The order of the PML conductivity profile curve (default)
fprintf(fid, 'n = 4;\n');

% Maximum reflection at PML (default)
fprintf(fid, 'R0 = 1e-7;\n');

% Parameter mimicing the conductivity profile in the PML, applicable to dispersive materials only. (default)
% See the documentation PDF, section 3.2.6.
fprintf(fid, 'kappa_max = 1;\n\n');

% Number of PML cells in each direction.
fprintf(fid, 'Dxl = %.15e;\n', Dxl);
fprintf(fid, 'Dxu = %.15e;\n', Dxu);
fprintf(fid, 'Dyl = %.15e;\n', Dyl);
fprintf(fid, 'Dyu = %.15e;\n', Dyu);
fprintf(fid, 'Dzl = %.15e;\n', Dzl);
fprintf(fid, 'Dzu = %.15e;\n\n', Dzu);
fclose(fid);

%% Done generating input file

fprintf('Generated input script: %s\n', input_filename);
fprintf('========== SIMULATION CONFIGURATION ==========\n');
fprintf('Wavelength:        %.2f um\n', lambda*1e6);
fprintf('Grid size (I,J,K): (%d, %d, %d)\n', I, J, K);
fprintf('Cell size:         %.2f nm\n', lambda/4*1e9);
fprintf('Timesteps:         %d\n', Nt);
fprintf('PML thickness:     %d cells\n', PMLSize(1));
fprintf('Use PSTD:          %d\n', use_pstd);
fprintf('============================================\n');

%% 4. Material Specification

% We now setup the quantities specified in section 4 of the PDF documentation.
% These can be setup in an existing .mat or .m file if the user desires.
% In which case, it is necessary to include its name as the material_file input to iteratefdtd_matrix.
% In this example, we will use the functions in tdms/tests/system/data/input_generation/matlab/ 
% to generate the material inputs at runtime (IE, now).
% For more information about the functions called here, see the documentation in the source files 
% located in the aforementioned directory.

% The shape of the scattering object(s) that will be present in the simulation
% 'cyl': cylinder, 'sph': sphere, 'fs': freespace, 'sc': point-source
obstacle_fs = 'fs';
% The (relative) refractive index of the scattering obstacle
refind = 1.42;

% See S4 of the PDF documentation for explanations of the composition_matrix and material_matrix.
% See the docstring in composition_matrix_builder.m for an explanation of the function.
% When defining your own obstacles of custom shape, you will need to define the composition matrix accordingly.

% Due to the way iteratefdtd_matrix is coded, the material_file must
% contain variables under the names composition_matrix and material_matrix.
% We now produce and save the material file for the freespace simulation

composition_matrix = composition_matrix_builder(input_filename, obstacle_fs, 0.);
material_matrix = [1 refind^2 1 0 0 0     0     0     0 0 0];

material_file = filename + "_material.mat";
save(material_file, 'material_matrix', 'composition_matrix', '-v7.3');
fprintf('Saved material_file: %s\n', material_file);

%% 3.2.2 Source file specification
% If our input_filename did not specify that we wish to use a matlab function to compute the incident fields on the 
% interface planes, we could provide a pre-made .mat file containing this information to iteratefdtd_matrix by 
% populating the illfile variable.
% Since we do not wish to do this, we leave the name empty and iteratefdtd_matrix will infer from the input file that 
% we want to compute the source fields from scratch.
illfile = '';

%% Use iteratefdtd_matrix to setup the input file(s).
% Create the input to the simulation that has no obstacle, and only models free space.
% Write the created input file to the filename file.
filename = filename + ".mat";
iteratefdtd_matrix(input_filename, 'filesetup', filename, material_file, illfile);

fprintf('Simulation input: %s\n', filename);
fprintf('==========================================\n');

end
