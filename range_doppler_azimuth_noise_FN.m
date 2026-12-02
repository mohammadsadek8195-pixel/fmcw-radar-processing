%% start
clear all; %#ok<CLALL>
close all;
clc

b_video = false;
b_detailed_figures = true;
%% init
sensor.c0 = 299792458;
% sensor rangegate length
sensor.rg_m = 0.5;
%
sensor.B_Hz = sensor.c0/(2*sensor.rg_m);
sensor.fc = 76.5e9;
sensor.lambda = sensor.c0/sensor.fc;
sensor.nofSamples = 512;
sensor.nofChirps = 256;
sensor.Ranges_m = (0:(sensor.nofSamples-1))*sensor.rg_m;
sensor.fs = 10e6;
sensor.dt = 1/sensor.fs;
sensor.c_sampling = 'IQ'; % 'IQ' = complex, 'I' = real
sensor.noise = 0.1*100;
% calculate slope (in MHz/us)
sensor.slope_MHz_us = (sensor.B_Hz/1e6) / ( (sensor.nofSamples-1)*sensor.dt/1e-6);
% get chirp time (rounded in 10us)
sensor.chirp_time_s = ceil(sensor.nofSamples*sensor.dt/(10e-6))*10e-6;
% calculate sensor measurement period
sensor.period_s = sensor.chirp_time_s * sensor.nofChirps;
% calculate Doppler resolution
sensor.doppler_res = sensor.lambda/(2*sensor.period_s);
sensor.Velocities_ms = ((-sensor.nofChirps/2):(sensor.nofChirps/2-1))*sensor.doppler_res;
% antennas: assuming lambda/2 distance (virtual)
sensor.nofRxAntennas = 16;
sensor.antennas_pos = (0:sensor.nofRxAntennas-1)*(sensor.lambda/2);
sensor.Azimuths_deg = asind(((-sensor.nofRxAntennas/2):(sensor.nofRxAntennas/2-1))/sensor.nofRxAntennas/0.5);
% plot 'sensor' 
fprintf('Sensor = \n');
disp(sensor)

% Creating a fixed noise 
rng(42); 
noise_shape = [sensor.nofSamples, sensor.nofChirps, sensor.nofRxAntennas];
static_noise_array = sensor.noise * (randn(noise_shape) + 1i*randn(noise_shape));
sensor.noise_array = static_noise_array;

%% define scenario (sensor is at 0,0,0)
startX = 200; %m
startY = 50;  %m
startZ = 0;   %m
t_update = 50e-3; %s
start_v = 15; %m/s, 15
const_a = -0.5; % m/s^2

x = startX;
y = startY;
z = startZ;
v_x = start_v;
v_y = 0;
a_x = const_a;
a_y = 0;
t = 0;

% Load targets matrix, columns: [R_m, az_deg, v_ms, rcs_dBsm]
loaded = load('radar_targets.mat');
mat = loaded.targets;  % 50x4 matrix
target = struct('R_m',      num2cell(mat(:,1)), ...
                'az_deg',   num2cell(mat(:,2)), ...
                'v_ms',     num2cell(mat(:,3)), ...
                'rcs_dBsm', num2cell(mat(:,4)));
target = target(:).';  % row struct array (1x50)
fprintf('Loaded %d targets from radar_targets.mat\n', numel(target));

% if b_video
%   filenameVideo = 'video.mp4';
%   vid = VideoWriter(filenameVideo,'MPEG-4');
%   dt_s = t_update;
%   vid.FrameRate = 1/dt_s;
%   vid.Quality = 95;
%   vid.open();
% end

while(x >= 0)
  %% cartesian to spherical
  [azi,elevation,r] = cart2sph(x,y,z);
  if b_detailed_figures
    r = 50; %#ok<UNRCH>
    azi = -30/180*pi; %-30
    v_x = 5/(0.5*sqrt(3));%1.5; % 15
    v_y = 0;
    [x,y,z] = sph2cart(azi,0,r)
  end
  
  %% calculate ADC singal from target and sensor settings
  signal_adc = f_calcSignal(sensor, target);

  %% calculate FFTs
  % range FFT
  rangeFFT_window = repmat(chebwin(sensor.nofSamples),[1 sensor.nofChirps sensor.nofRxAntennas]);
  rangeFFT = fft(signal_adc .* rangeFFT_window, sensor.nofSamples, 1);
  % Doppler FFT
  rangeDopplerFFT_window = shiftdim(repmat(chebwin(sensor.nofChirps),[1 sensor.nofRxAntennas sensor.nofSamples ]),2);
  rangeDopplerFFT = fftshift(fft(rangeFFT .* rangeDopplerFFT_window, sensor.nofChirps, 2),2);
  % Azimuth FFT
  azimuthFFT_window = shiftdim(repmat(chebwin(sensor.nofRxAntennas,30),[1 sensor.nofSamples sensor.nofChirps]),1);
  radarCube = fftshift(fft(rangeDopplerFFT .* azimuthFFT_window, sensor.nofRxAntennas, 3), 3);
  radarCube_dB = 20*log10(abs(radarCube)); % calculate cube in dB
  
  % Calculate noise floor per range gate using a simple CFAR algo
  Bsorted_dB = sort(max(radarCube_dB, [], 3), 2);   % sort cube in Doppler using maximum in beam direction
  CFAR_hist = round(0.77 * size(Bsorted_dB, 2));    % define CFAR threshold
  noise_rg_dB = Bsorted_dB(:, CFAR_hist);           % define noise threshold for each range gate (1st dimension) 
  
  % get peaks above noise threshold
  peaks = radarCube_dB > (noise_rg_dB + 10);        % take values which are 10 dB above the noise threshold
  peaks_2D = any(peaks, 3);                         % find any values which are above the threshold in the beam direction (antennas)

  % get peaks (3db below maximum) & maximum
  [maxCube,indMax] = max(abs(radarCube(:)));
  peaksIdx = find(abs(radarCube) > maxCube/2);
  [maxRangeBin,maxDopplerBin,maxAzBin] = ind2sub(size(radarCube),indMax);
  [X,Y,Z] = ind2sub(size(radarCube),peaksIdx);

  % %% plot deailed figures
  % if b_detailed_figures
  %   % adc - use with doppler = 0
  %   figure('unit','normalized','position',[0.1 0.1 0.6 0.4]); %#ok<UNRCH>
  %   plot(1:sensor.nofSamples, real(sum(signal_adc(:,:,maxAzBin),2)),'Displayname','Real - ADC'); hold on
  %   plot(1:sensor.nofSamples, imag(sum(signal_adc(:,:,maxAzBin),2)),'Displayname','Imag - ADC'); hold on
  %   title('ADC signal')
  %   grid on; box on;
  %   axis tight;
  %   xlabel('Samples');
  %   ylabel('ADC signal amplitude');
  %   legend(gca,'location','southeast');
  %   %
  %   figure('unit','normalized','position',[0.1 0.1 0.6 0.4]);
  %   plot((1:sensor.nofSamples)*sensor.dt/1e-6, real(sum(signal_adc(:,:,maxAzBin),2)), 'Displayname','Real - ADC'); hold on
  %   plot((1:sensor.nofSamples)*sensor.dt/1e-6, imag(sum(signal_adc(:,:,maxAzBin),2)), 'Displayname','Imag - ADC'); hold on
  %   title('ADC signal - zoomed')
  %   grid on; box on;
  %   axis tight;
  %   xlabel('Time in \mus');
  %   ylabel('ADC signal amplitude');
  %   legend(gca,'location','southeast');
  %   xlim([0 4])
  % 
  %   % range - use with doppler = 0
  %   figure('unit','normalized','position',[0.1 0.1 0.6 0.4]);
  %   plot(1:sensor.nofSamples, rangeFFT_window(:,1,1), 'Displayname','Chebyshev window - Range'); hold on
  %   title('Range FFT window - Chebychev')
  %   xlabel('Samples');
  %   ylabel('Amplitude');
  %   grid on; box on;
  %   axis tight;
  %   legend(gca,'location','southeast');
  %   % range FFT (w/  and w/o window)
  %   rangeFFT_wo_win = fft(signal_adc, sensor.nofSamples, 1);
  %   figure('unit','normalized','position',[0.1 0.1 0.6 0.4]);
  %   plot(1:sensor.nofSamples, 20*log10(abs(sum(rangeFFT(:,:,1),2))), ...
  %     'Displayname','Range FFT (w/  windowing)','Linewidth',2); hold on
  %   plot(1:sensor.nofSamples, 20*log10(abs(sum(rangeFFT_wo_win(:,:,1),2))), 'Displayname','Range FFT (w/o windowing)'); hold on
  %   xlabel('Range in bins (samples)');
  %   ylabel('|FFT|^2 in dB');
  %   title('Range FFT')
  %   grid on; box on;
  %   axis tight;
  %   legend(gca,'location','southeast');
  %   % range FFT with range in m
  %   figure('unit','normalized','position',[0.1 0.1 0.6 0.4]);
  %   plot(sensor.Ranges_m, 20*log10(abs(sum(rangeFFT(:,:,maxAzBin),2))), '-o', 'Displayname','Range FFT (w/  windowing)', 'Linewidth',2); hold on
  %   xlabel('Range in m');
  %   ylabel('|FFT|^2 in dB');
  %   title('Range FFT')
  %   grid on; box on;
  %   axis tight;
  %   legend(gca,'location','southeast');
  %   % range FFT with frequency in MHz
  %   figure('unit','normalized','position',[0.1 0.1 0.6 0.4]);
  %   plot(2*sensor.Ranges_m/sensor.c0/1e-6*sensor.slope_MHz_us, 20*log10(abs(sum(rangeFFT(:,:,maxAzBin),2))), 'Displayname','Range FFT (w/  windowing)', 'Linewidth',2); hold on
  %   xlabel('Range as beat frequency in MHz');
  %   ylabel('|FFT|^2 in dB');
  %   title('Range FFT')
  %   grid on; box on;
  %   axis tight;
  %   legend(gca,'location','southeast');
  % 
  %   % doppler
  %   figure('unit','normalized','position',[0.1 0.1 0.6 0.4]);
  %   plot(1:sensor.nofChirps, real(rangeFFT(maxRangeBin,:,1)), 'Displayname','Real - Doppler time'); hold on
  %   plot(1:sensor.nofChirps, imag(rangeFFT(maxRangeBin,:,1)), 'Displayname','Imag - Doppler time'); hold on
  %   title(sprintf('Doppler time at range bin = %d (range = %5.2f m)',maxRangeBin,(maxRangeBin-1)*sensor.rg_m))
  %   xlabel('Chirps / Ramps');
  %   ylabel('Amplitude');
  %   grid on; box on;
  %   axis tight;
  %   legend(gca,'location','southeast');
  %   %
  %   figure('unit','normalized','position',[0.1 0.1 0.6 0.4]);
  %   plot((1:sensor.nofChirps)*sensor.chirp_time_s/1e-3, real(rangeFFT(maxRangeBin,:,1)), 'Displayname','Real - Doppler time'); hold on
  %   plot((1:sensor.nofChirps)*sensor.chirp_time_s/1e-3, imag(rangeFFT(maxRangeBin,:,1)), 'Displayname','Imag - Doppler time'); hold on
  %   title(sprintf('Doppler time (zoomed) at range bin = %d (range = %5.2f m)',maxRangeBin,(maxRangeBin-1)*sensor.rg_m))
  %   xlabel('Time in ms');
  %   ylabel('Amplitude');
  %   grid on; box on;
  %   axis tight;
  %   legend(gca,'location','southeast');
  %   xlim([0 2])
  % 
  %   figure('unit','normalized','position',[0.1 0.1 0.6 0.4]);
  %   plot(1:sensor.nofChirps, rangeDopplerFFT_window(1,:,1), 'Displayname','Chebyshev window - Doppler'); hold on
  %   title('Doppler FFT window - Chebychev')
  %   xlabel('Chirps / Ramps');
  %   ylabel('Amplitude');
  %   grid on; box on;
  %   axis tight;
  %   legend(gca,'location','southeast');
  %   %
  %   figure('unit','normalized','position',[0.1 0.1 0.6 0.4]);
  %   plot(1:sensor.nofChirps, 20*log10(abs(rangeDopplerFFT(maxRangeBin,:,maxAzBin))), ...
  %     'Displayname','Doppler FFT (w/  windowing)','Linewidth',2); hold on
  %   xlabel('Doppler in bins (samples)');
  %   ylabel('|FFT|^2 in dB');
  %   title(sprintf('Doppler FFT at range bin = %d (range = %5.2f m)',maxRangeBin,(maxRangeBin-1)*sensor.rg_m));
  %   grid on; box on;
  %   axis tight;
  %   legend(gca,'location','southeast');
  %   %
  %   figure('unit','normalized','position',[0.1 0.1 0.6 0.4]);
  %   plot(((-sensor.nofChirps/2):(sensor.nofChirps/2-1))/(sensor.nofChirps*sensor.chirp_time_s)/1e3, 20*log10(abs(rangeDopplerFFT(maxRangeBin,:,maxAzBin))), ...
  %     'Displayname','Doppler FFT (w/  windowing)','Linewidth',2); hold on
  %   xlabel('Doppler as frequency in kHz');
  %   ylabel('|FFT|^2 in dB');
  %   title(sprintf('Doppler FFT at range bin = %d (range = %5.2f m)',maxRangeBin,(maxRangeBin-1)*sensor.rg_m));
  %   grid on; box on;
  %   axis tight;
  %   legend(gca,'location','southeast');
  %   %
  %   figure('unit','normalized','position',[0.1 0.1 0.6 0.4]);
  %   plot(sensor.Velocities_ms, 20*log10(abs(rangeDopplerFFT(maxRangeBin,:,maxAzBin))), ...
  %     'Displayname','Doppler FFT (w/  windowing)','Linewidth',2); hold on
  %   xlabel('Doppler in m/s');
  %   ylabel('|FFT|^2 in dB');
  %   title(sprintf('Doppler FFT at range bin = %d (range = %5.2f m)',maxRangeBin,(maxRangeBin-1)*sensor.rg_m));
  %   grid on; box on;
  %   axis tight;
  %   legend(gca,'location','southeast');
  % 
  %   % Range-Doppler-Map
  %   figure('unit','normalized','position',[0.1 0.1 0.4 0.4]);
  %   imagesc(sensor.Velocities_ms, sensor.Ranges_m, 20*log10(abs(squeeze(radarCube(:,:,maxAzBin)))));
  %   title('Range Doppler Map')
  %   xlabel('Doppler/Velocity in m/s')
  %   ylabel('Range in m')
  %   set(gca,'clim',[50 130]);
  % 
  %   % Azimuth
  %   figure('unit','normalized','position',[0.1 0.1 0.6 0.4]);
  %   plot((1:sensor.nofRxAntennas), real(squeeze(rangeDopplerFFT(maxRangeBin,maxDopplerBin,:))), 'Displayname','Real - Azimuth phases'); hold on
  %   plot((1:sensor.nofRxAntennas), imag(squeeze(rangeDopplerFFT(maxRangeBin,maxDopplerBin,:))), 'Displayname','Imag - Azimuth phases'); hold on
  %   title(sprintf('Azimuth signals in time at range bin = %d (range = %5.2f m) and Doppler bin = %d (velocity = %5.2f m/s)',...
  %     maxRangeBin,(maxRangeBin-1)*sensor.rg_m,maxDopplerBin,sensor.Velocities_ms(maxDopplerBin)));
  % 
  %   xlabel('Phases in bins');
  %   ylabel('Amplitude');
  %   grid on; box on;
  %   axis tight;
  %   legend(gca,'location','southeast');
  %   %
  %   figure('unit','normalized','position',[0.1 0.1 0.6 0.4]);
  %   plot((0:sensor.nofRxAntennas-1)*sensor.lambda/2/1e-3, real(squeeze(rangeDopplerFFT(maxRangeBin,maxDopplerBin,:))), 'Displayname','Real - Azimuth phases'); hold on
  %   plot((0:sensor.nofRxAntennas-1)*sensor.lambda/2/1e-3, imag(squeeze(rangeDopplerFFT(maxRangeBin,maxDopplerBin,:))), 'Displayname','Imag - Azimuth phases'); hold on
  %   title(sprintf('Azimuth signals in time at range bin = %d (range = %5.2f m) and Doppler bin = %d (velocity = %5.2f m/s)',...
  %     maxRangeBin,(maxRangeBin-1)*sensor.rg_m,maxDopplerBin,sensor.Velocities_ms(maxDopplerBin)));
  %   xlabel('Phases in mm');
  %   ylabel('Amplitude');
  %   grid on; box on;
  %   axis tight;
  %   legend(gca,'location','southeast');
  %   %
  %   figure('unit','normalized','position',[0.1 0.1 0.6 0.4]);
  %   plot(sensor.Azimuths_deg, 20*log10(abs(squeeze(radarCube(maxRangeBin,maxDopplerBin,:)))), ...
  %     'Displayname','Azimuth FFT (w/  windowing)','Linewidth',2); hold on
  %   xlabel('Azimuth in deg');
  %   ylabel('|FFT|^2 in dB');
  %   title(sprintf('Azimuth FFT at range bin = %d (range = %5.2f m) and Doppler bin = %d (velocity = %5.2f m/s)',...
  %     maxRangeBin,(maxRangeBin-1)*sensor.rg_m,maxDopplerBin,sensor.Velocities_ms(maxDopplerBin)));
  %   grid on; box on;
  %   axis tight;
  %   legend(gca,'location','southeast');
  % end
 
  %% plot
  if ~exist('h_RD','var')

    figure('unit','normalized','position',[0.1 0.1 0.85 0.8]);

    % range Doppler
    subplot(2,3,1); hold off;
    h_RD = imagesc(sensor.Velocities_ms, sensor.Ranges_m, 20*log10(abs(squeeze(radarCube(:,:,maxAzBin)))));
    title('Range Doppler Map')
    xlabel('Doppler/Velocity in m/s')
    ylabel('Range in m')
    set(gca,'clim',[50 130]);

    % range Azimuth
    subplot(2,3,2); hold off;
    h_RA = imagesc(1:sensor.nofRxAntennas, sensor.Ranges_m, 20*log10(abs(squeeze(radarCube(:,maxDopplerBin,:)))));
    title('Range Azimuth Map')
    xlabel('Azimuth angle in deg')
    ylabel('Range in m')
    set(gca,'clim',[50 130]);
    set(gca,'Xtick',1:sensor.nofRxAntennas);
    for k=1:sensor.nofRxAntennas
      xticklabels(k) = {sprintf('%+5.1f', round(sensor.Azimuths_deg(k)*10)/10)}; %#ok<SAGROW>
    end
    set(gca,'Xticklabel',round(sensor.Azimuths_deg*10)/10);
    set(gca,'XTickLabelRotation',90);

    % Azimuth
    subplot(2,3,4); hold off;
    h_Az = plot(sensor.Azimuths_deg, 20*log10(abs(squeeze(radarCube(maxRangeBin,maxDopplerBin,:)))));
    xlabel('Azimuth angle in deg')
    ylabel('Power in dB')
    grid on; box on;
    ylim([80 150]);
    xlim([-90 90]);

    % 3d cube
    subplot(2,3,5); hold off
    h_cube = scatter3(sensor.Ranges_m(X), sensor.Velocities_ms(Y), sensor.Azimuths_deg(Z),'sr');
    xlim([sensor.Ranges_m(1) sensor.Ranges_m(end)]);
    ylim([sensor.Velocities_ms(1) sensor.Velocities_ms(end)]);
    zlim([sensor.Azimuths_deg(1) sensor.Azimuths_deg(end)]);
    xlabel('Range in m')
    ylabel('Doppler in m/s')
    zlabel('Azimuth in deg')
    title('Radar Cube resp. Peaks')
    view([-20 40]);
    
    % show target
    subplot(2,3,[3 6]); hold off;
    h_target = quiver(y, x,-v_y,-v_x,2,'marker','o');
    grid on; box on;
    xlabel('Target y in m');
    ylabel('Target x in m');
    ylim([0 sensor.rg_m*sensor.nofSamples]);
    xlim([-64 64]);
    title(sprintf('Target: x = %5.2f, y = %5.2f, v_x = %5.2f',x,y,v_x));
    set(gca,'xdir','reverse');
  else
    % just update
    h_RD.CData = 20*log10(abs(squeeze(radarCube(:,:,maxAzBin))));
    h_RA.CData = 20*log10(abs(squeeze(radarCube(:,maxDopplerBin,:))));
    h_Az.YData = 20*log10(abs(squeeze(radarCube(maxRangeBin,maxDopplerBin,:))));
    h_cube.XData = sensor.Ranges_m(X);
    h_cube.YData = sensor.Velocities_ms(Y);
    h_cube.ZData = sensor.Azimuths_deg(Z);
    h_target.XData = y;
    h_target.YData = x;
    h_target.UData = -v_y;
    h_target.VData = -v_x;
    h_target.Parent.Title.String = sprintf('Target: x = %5.2f, y = %5.2f, v_x = %5.2f',x,y,v_x);
  end
  drawnow
  
  if b_video && isvalid(h_RD)
    try
      print(gcf, 'tmp.png', '-dpng');
      tmpImg = imread('tmp.png');
      vid.writeVideo(tmpImg);
    catch
%       break;
    end
  else
%     break;
  end
  
  if b_detailed_figures; break; end %#ok<UNRCH>
  
  %% test for breaking behavior
  if (v_x <= 0) && (v_y == 0); break; end
  %% update cartesian values
  t = t + t_update;
  v_x = v_x + a_x * t_update;
  v_y = v_y + a_y * t_update;
  x = x - v_x * t_update;
  y = y - v_y * t_update;
  
end

% if b_video
%   vid.close();
% end
% disp('Finished');

%%% EXTERNAL FUNCTIONS
function signal_adc = f_calcSignal(sensor, target)
  %% calculate ADC signal
  signal_adc = complex(zeros(sensor.nofSamples, sensor.nofChirps, sensor.nofRxAntennas, 'double'));
  %
  for currTargetIdx = 1:numel(target)
    % define amplitude of returned signal
    A = 10^(target(currTargetIdx).rcs_dBsm/10);
    % target range in time
    curr_tau_s = (2*target(currTargetIdx).R_m/sensor.c0); 
    % beat frequency of target
    curr_BeatFrequency = (curr_tau_s/1e-6)*sensor.slope_MHz_us*1e6;
    % phases for doppler shift
    velocity_phase = (0:(sensor.nofChirps-1))*2*pi*2*target(currTargetIdx).v_ms*sensor.chirp_time_s/sensor.lambda;
    % phases for azimuth shift
    azimuth_phase = 2*pi/sensor.lambda*sensor.antennas_pos*sind(target(currTargetIdx).az_deg);
    % calculate signals
    currSignal = reshape(...
                  reshape(A*exp(2i*pi*curr_BeatFrequency.*(0:(sensor.nofSamples-1)).' *sensor.dt) * exp(1i*velocity_phase),...
                  [],1) ...
                        * exp(1i*azimuth_phase),...
                 sensor.nofSamples, sensor.nofChirps, sensor.nofRxAntennas);
    signal_adc = signal_adc + currSignal;
  end
  % add some noise
  signal_adc = signal_adc + sensor.noise_array;
end

% 1. Generate the exact maps used in your plots
RDM_dB = 20*log10(abs(squeeze(radarCube(:,:,maxAzBin))));
RAM_dB = 20*log10(abs(squeeze(radarCube(:,maxDopplerBin,:))));

% 2. Extract the true Target Coordinates (like your scatter3 plot)
maxCube = max(abs(radarCube(:)));
peaksIdx = find(abs(radarCube) > maxCube/2);
[PeakR_idx, PeakD_idx, PeakA_idx] = ind2sub(size(radarCube), peaksIdx);

Target_Range_m = sensor.Ranges_m(PeakR_idx);
Target_Velocity_ms = sensor.Velocities_ms(PeakD_idx);
Target_Azimuth_deg = sensor.Azimuths_deg(PeakA_idx);

% --- UPDATED SAVE COMMAND ---
save('radar_cube_matlab.mat', ...
    'radarCube', 'sensor', 'maxRangeBin', 'maxAzBin', 'radarCube_dB', 'peaks_2D', ...
    'RDM_dB', 'RAM_dB', ...
    'Target_Range_m', 'Target_Velocity_ms', 'Target_Azimuth_deg');
fprintf('Exported: radar_cube_matlab.mat\n');