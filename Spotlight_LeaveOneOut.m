% Main script for fMRI Decoding Analysis with Leave-One-Out Cross-Validation

mainpath = 'N:\Experimental_Data\Max Lobel\IAPS\fMRI Analysis\Decoding Analysis\BetaS2LSS_Output\Reshaped Files';
pl_nt_output_dir = 'N:\Experimental_Data\Max Lobel\Within VS Across Participants Comparison\Spotlight Analysis\Results\LOSO\PleasantNeutral';
up_nt_output_dir = 'N:\Experimental_Data\Max Lobel\Within VS Across Participants Comparison\Spotlight Analysis\Results\LOSO\UnpleasantNeutral';

% Parameters
ROI_radius = 6;
MAX_WORKERS = 6;
NUM_SUBJECTS = 20;
MIN_TRAIN_SUBJECTS = 5; % Minimum number of training subjects needed

% Create output directories if they don't exist
if ~exist(pl_nt_output_dir, 'dir')
    mkdir(pl_nt_output_dir);
    fprintf('Created output directory: %s\n', pl_nt_output_dir);
end

if ~exist(up_nt_output_dir, 'dir')
    mkdir(up_nt_output_dir);
    fprintf('Created output directory: %s\n', up_nt_output_dir);
end

% Precompute ROI offsets (do this once for all processing)
voxel_offset = ceil(ROI_radius/3);
[offset_x, offset_y, offset_z] = meshgrid(-voxel_offset:voxel_offset, -voxel_offset:voxel_offset, -voxel_offset:voxel_offset);
offset_x = offset_x(:); offset_y = offset_y(:); offset_z = offset_z(:);
offset_dist = sqrt(offset_x.^2 + offset_y.^2 + offset_z.^2) * 3;
valid_offsets = offset_dist <= ROI_radius;
offset_x = offset_x(valid_offsets);
offset_y = offset_y(valid_offsets);
offset_z = offset_z(valid_offsets);

% Process each decoding task separately
decode_tasks = ["Pl_vs_Nt", "Up_vs_Nt"];
for task_idx = 1:length(decode_tasks)
    decode_task = decode_tasks(task_idx);
    
    if decode_task == "Pl_vs_Nt"
        fprintf('\n\n===== Processing Pleasant vs. Neutral =====\n\n');
        output_dir = pl_nt_output_dir;
        condition1 = 'Pleasant';
        condition2 = 'Neutral';
    else
        fprintf('\n\n===== Processing Unpleasant vs. Neutral =====\n\n');
        output_dir = up_nt_output_dir;
        condition1 = 'Unpleasant';
        condition2 = 'Neutral';
    end
    
    % File to save full results
    full_results_file = fullfile(output_dir, 'LOO_full_results.mat');

    % Check for existing results to resume from
    if exist(full_results_file, 'file')
        fprintf('Found existing results file. Loading to resume processing...\n');
        load(full_results_file, 'LOOAcc', 'last_completed_fold');
        start_fold = last_completed_fold + 1;
        fprintf('Resuming from leave-one-out fold %d\n', start_fold);
    else
        LOOAcc = nan(NUM_SUBJECTS, 53*63*46); % One row per left-out subject
        last_completed_fold = 0;
        start_fold = 1;
    end
    
    % Pre-load all subjects' data for this comparison
    fprintf('Loading data for %s vs. %s comparison...\n', condition1, condition2);
    all_condition1_data = cell(1, NUM_SUBJECTS); % Pleasant or Unpleasant
    all_condition2_data = cell(1, NUM_SUBJECTS); % Neutral
    
    for SubNum = 1:NUM_SUBJECTS
        try
            % Load the appropriate condition files based on the current comparison
            if decode_task == "Pl_vs_Nt"
                cond1_file = fullfile(mainpath, sprintf('Pl%d.mat', SubNum));
                cond1_data = load(cond1_file, 'Pl');
                all_condition1_data{SubNum} = cond1_data.Pl;
            else % Up_vs_Nt
                cond1_file = fullfile(mainpath, sprintf('Up%d.mat', SubNum));
                cond1_data = load(cond1_file, 'Up');
                all_condition1_data{SubNum} = cond1_data.Up;
            end
            
            % Load neutral data (used in both comparisons)
            cond2_file = fullfile(mainpath, sprintf('Nt%d.mat', SubNum));
            cond2_data = load(cond2_file, 'Nt');
            all_condition2_data{SubNum} = cond2_data.Nt;
            
            fprintf('Loaded data for Subject %d - dims: %s [%d×%d], %s [%d×%d]\n', ...
                SubNum, condition1, size(all_condition1_data{SubNum},1), size(all_condition1_data{SubNum},2), ...
                condition2, size(all_condition2_data{SubNum},1), size(all_condition2_data{SubNum},2));
        catch load_err
            fprintf('Error loading data for Subject %d: %s\n', SubNum, load_err.message);
            all_condition1_data{SubNum} = [];
            all_condition2_data{SubNum} = [];
        end
    end
    
    % Identify voxels that have valid data for ALL subjects
    fprintf('\nFinding voxels with valid data across ALL subjects...\n');
    total_voxels = 53*63*46;
    
    % Find valid subjects (those with data)
    valid_subjects = [];
    for SubNum = 1:NUM_SUBJECTS
        if ~isempty(all_condition1_data{SubNum}) && ~isempty(all_condition2_data{SubNum})
            valid_subjects = [valid_subjects, SubNum];
        end
    end
    fprintf('Found %d subjects with valid data\n', length(valid_subjects));
    
    if isempty(valid_subjects)
        error('No subjects with valid data found. Cannot proceed with analysis.');
    end
    
    % Initialize mask of valid voxels (start with all true)
    all_valid_voxels = true(total_voxels, 1);
    
    % Update mask with voxels valid across all subjects
    for SubNum = valid_subjects
        % Create mask for this subject (voxels with no NaNs in either condition)
        subj_valid_mask = ~any(isnan(all_condition1_data{SubNum}), 2) & ~any(isnan(all_condition2_data{SubNum}), 2);
        
        % Update overall mask (logical AND)
        all_valid_voxels = all_valid_voxels & subj_valid_mask;
        
        % Report progress
        fprintf('Subject %d: %d valid voxels, %d voxels valid so far across all subjects\n', ...
            SubNum, sum(subj_valid_mask), sum(all_valid_voxels));
    end
    
    % Get list of valid voxels
    valid_voxel_indices = find(all_valid_voxels); 
    
    fprintf('\nFound %d voxels (%.2f%% of total) with valid data across all subjects\n', ...
        length(valid_voxel_indices), 100*length(valid_voxel_indices)/total_voxels);
    
    % Run Leave-One-Out cross-validation
    for test_subj = start_fold:NUM_SUBJECTS
        try
            fprintf('\n==== Leave-One-Out: Using Subject %d as test data ====\n', test_subj);
            
            % Skip if test subject has no data
            if isempty(all_condition1_data{test_subj}) || isempty(all_condition2_data{test_subj})
                fprintf('Subject %d has no data, skipping...\n', test_subj);
                continue;
            end
            
            % Find intersection of valid voxels for the current test subject and the all-subjects-valid mask
            test_valid_mask = ~isnan(all_condition1_data{test_subj}(:,1)) & ~isnan(all_condition2_data{test_subj}(:,1)) & all_valid_voxels;
            test_valid_indices = find(test_valid_mask);
            
            % Process only those voxels where test subject has valid data
            total_voxels_to_process = length(test_valid_indices);
            fprintf('Found %d valid voxels for test subject %d that are also valid across all subjects\n', ...
                total_voxels_to_process, test_subj);
            
            % Initialize parallel pool
            ensure_parallel_pool(MAX_WORKERS);
            
            % Checkpoint file - check if exists to resume from
            checkpoint_file = fullfile(output_dir, sprintf('LOO_testSubj%d_checkpoint.mat', test_subj));
            if exist(checkpoint_file, 'file')
                load(checkpoint_file, 'processed_voxels', 'fold_acc_partial');
                fprintf('Found checkpoint. %d voxels already processed for test subject %d\n', sum(processed_voxels), test_subj);
            else
                processed_voxels = false(1, total_voxels_to_process);
                fold_acc_partial = nan(1, 53*63*46);
            end
            
            % Calculate remaining voxels to process
            voxels_to_process = find(~processed_voxels);
            num_remaining = length(voxels_to_process);
            fprintf('Processing %d remaining voxels for test subject %d\n', num_remaining, test_subj);
            
            if num_remaining == 0
                fprintf('All voxels already processed for Subject %d. Moving to next subject.\n', test_subj);
                continue;
            end
            
            % Process in batches to save memory and allow checkpointing
            batch_size = 1000;
            num_batches = ceil(num_remaining / batch_size);
            
            batch = 1;
            while batch <= num_batches
                start_idx = (batch-1)*batch_size + 1;
                end_idx = min(batch*batch_size, num_remaining);
                fprintf('Processing batch %d/%d (voxels %d to %d) for test subject %d\n', batch, num_batches, start_idx, end_idx, test_subj);
                
                current_indices = voxels_to_process(start_idx:end_idx);
                current_batch = test_valid_indices(current_indices);
                batch_results = nan(1, length(current_batch));
                batch_voxel_info = cell(1, length(current_batch));
                
                try
                    % Ensure pool is available before each batch
                    ensure_parallel_pool(MAX_WORKERS);
                    
                    % Process the batch in parallel
                    parfor i = 1:length(current_batch)
                        voxel_idx = current_batch(i);
                        info = struct();
                        
                        try
                            % Get voxel coordinates
                            [x, y, z] = ind2sub([53, 63, 46], voxel_idx);
                            
                            % Create ROI mask based on this voxel as center
                            mask = zeros(53, 63, 46);
                            roi_x = x + offset_x;
                            roi_y = y + offset_y;
                            roi_z = z + offset_z;
                            
                            % Filter out invalid coordinates
                            valid = roi_x > 0 & roi_x <= 53 & ...
                                   roi_y > 0 & roi_y <= 63 & ...
                                   roi_z > 0 & roi_z <= 46;
                            roi_x = roi_x(valid);
                            roi_y = roi_y(valid);
                            roi_z = roi_z(valid);
                            
                            % Create mask with valid ROI voxels
                            for k = 1:length(roi_x)
                                mask(roi_x(k), roi_y(k), roi_z(k)) = 1;
                            end
                            
                            % Get linear indices of ROI voxels
                            roi_indices = find(mask);
                            roi_indices = roi_indices(roi_indices <= 153594); % Safety check
                            
                            % Now get intersection with the all-subjects-valid voxels
                            roi_valid_indices = intersect(roi_indices, valid_voxel_indices);
                            
                            % Count how many voxels were filtered out
                            original_count = length(roi_indices);
                            filtered_count = length(roi_valid_indices);
                            info.original_voxel_count = original_count;
                            info.filtered_voxel_count = filtered_count;
                            info.voxels_removed = original_count - filtered_count;
                            
                            % Skip if no valid ROI voxels across all subjects
                            if isempty(roi_valid_indices)
                                info.status = 'Skipped';
                                info.reason = 'No ROI voxels with valid data for all subjects';
                                batch_voxel_info{i} = info;
                                continue;
                            end
                            
                            % Extract test data from both conditions for valid ROI voxels
                            cond1_test_data = all_condition1_data{test_subj}(roi_valid_indices, :);
                            cond2_test_data = all_condition2_data{test_subj}(roi_valid_indices, :);
                            
                            % Number of valid voxels in ROI for test subject
                            n_valid_voxels = size(cond1_test_data, 1);
                            
                            % Transpose to get samples as rows for SVM
                            X_test_cond1 = cond1_test_data'; % Now samples x features: n_samples x n_valid_voxels
                            X_test_cond2 = cond2_test_data';
                            
                            % Collect training data from all training subjects
                            train_subjects_used = 0;
                            X_train_cond1_all = [];
                            X_train_cond2_all = [];
                            
                            % For each potential training subject
                            for train_subj = 1:NUM_SUBJECTS
                                % Skip test subject and subjects with no data
                                if train_subj == test_subj || isempty(all_condition1_data{train_subj}) || isempty(all_condition2_data{train_subj})
                                    continue;
                                end
                                
                                % Extract data for the valid ROI voxels from this training subject
                                cond1_train_data = all_condition1_data{train_subj}(roi_valid_indices, :);
                                cond2_train_data = all_condition2_data{train_subj}(roi_valid_indices, :);
                                
                                % This subject has valid data for all required voxels (already filtered above)
                                train_subjects_used = train_subjects_used + 1;
                                
                                % Add this subject's data to the training set (transpose to get samples as rows)
                                X_train_cond1_all = [X_train_cond1_all; cond1_train_data']; % Each subject adds n_samples rows
                                X_train_cond2_all = [X_train_cond2_all; cond2_train_data'];
                            end
                            
                            info.train_subjects = train_subjects_used;
                            info.valid_features = n_valid_voxels;
                            
                            % Skip if not enough training subjects
                            if train_subjects_used < MIN_TRAIN_SUBJECTS
                                info.status = 'Skipped';
                                info.reason = sprintf('Only %d training subjects had valid data', train_subjects_used);
                                batch_voxel_info{i} = info;
                                continue;
                            end
                            
                            % Combine all training data and create labels
                            X_train = [X_train_cond1_all; X_train_cond2_all]; 
                            y_train = [ones(size(X_train_cond1_all, 1), 1); -ones(size(X_train_cond2_all, 1), 1)];
                            
                            % Combine all test data and create labels
                            X_test = [X_test_cond1; X_test_cond2];
                            y_test = [ones(size(X_test_cond1, 1), 1); -ones(size(X_test_cond2, 1), 1)];
                            
                            % Z-score training data
                            train_mean = mean(X_train, 1);
                            train_std = std(X_train, 0, 1);
                            train_std(train_std == 0) = 1; % Avoid division by zero
                            
                            X_train_z = (X_train - train_mean) ./ train_std;
                            
                            % Apply same standardization to test data
                            X_test_z = (X_test - train_mean) ./ train_std;
                            
                            % Train SVM
                            svm_model = fitcsvm(X_train_z, y_train, 'KernelFunction', 'linear', 'BoxConstraint', 1);
                            
                            % Test SVM
                            y_pred = predict(svm_model, X_test_z);
                            accuracy = 100 * sum(y_pred == y_test) / length(y_test);
                            
                            % Store the result
                            batch_results(i) = accuracy;
                            
                            % Store success info
                            info.status = 'Success';
                            info.accuracy = accuracy;
                            info.train_samples = size(X_train, 1);
                            info.test_samples = size(X_test, 1);
                            
                        catch err
                            % Error processing this voxel
                            info.status = 'Error';
                            info.error = err.message;
                        end
                        
                        batch_voxel_info{i} = info;
                    end
                    
                    % Show summary info for a few voxels
                    num_to_show = min(5, length(current_batch));
                    indices_to_show = round(linspace(1, length(current_batch), num_to_show));
                    
                    for idx = indices_to_show
                        info = batch_voxel_info{idx};
                        if ~isempty(info) && isfield(info, 'status')
                            fprintf('Voxel %d: Status=%s', current_batch(idx), info.status);
                            if strcmp(info.status, 'Success')
                                fprintf(', Acc=%.1f%%, Train subjects=%d, Features=%d, Original=%d, Filtered=%d', ...
                                    info.accuracy, info.train_subjects, info.valid_features, ...
                                    info.original_voxel_count, info.filtered_voxel_count);
                            elseif strcmp(info.status, 'Skipped') && isfield(info, 'reason')
                                fprintf(', Reason=%s', info.reason);
                                if isfield(info, 'original_voxel_count') && isfield(info, 'filtered_voxel_count')
                                    fprintf(', Original=%d, Filtered=%d', info.original_voxel_count, info.filtered_voxel_count);
                                end
                            end
                            fprintf('\n');
                        end
                    end
                    
                    % Calculate average number of filtered voxels per ROI
                    successful_rois = 0;
                    total_removed = 0;
                    for i = 1:length(batch_voxel_info)
                        if isfield(batch_voxel_info{i}, 'voxels_removed')
                            successful_rois = successful_rois + 1;
                            total_removed = total_removed + batch_voxel_info{i}.voxels_removed;
                        end
                    end
                    avg_voxels_filtered_per_roi = 0;
                    if successful_rois > 0
                        avg_voxels_filtered_per_roi = total_removed / successful_rois;
                    end
                    
                    % Update results with this batch
                    for i = 1:length(current_batch)
                        voxel_idx = current_batch(i);
                        processed_voxels(current_indices(i)) = true;
                        if ~isnan(batch_results(i))
                            fold_acc_partial(voxel_idx) = batch_results(i);
                        end
                    end
                    
                    % Count valid results for this batch
                    valid_count = sum(~isnan(batch_results));
                    mean_acc = nanmean(batch_results);
                    
                    % Print batch summary with voxel filtering stats
                    fprintf('Batch %d complete: %d/%d voxels produced valid results. Mean accuracy: %.2f%%\n', ...
                        batch, valid_count, length(current_batch), mean_acc);
                    fprintf('Batch %d voxel filtering: Average %.1f voxels filtered out per ROI\n', ...
                        batch, avg_voxels_filtered_per_roi);
                    
                    % Save checkpoint
                    save(checkpoint_file, 'processed_voxels', 'fold_acc_partial', 'test_subj', '-v7.3');
                    
                    % Move to next batch
                    batch = batch + 1;
                    
                catch pool_error
                    % Parallel pool crashed - attempt recovery
                    fprintf('\n*** Parallel pool crashed during batch %d: %s ***\n', batch, pool_error.message);
                    fprintf('Attempting to recover and restart the batch...\n');
                    
                    % Close any existing problematic pool
                    try
                        if ~isempty(gcp('nocreate'))
                            delete(gcp('nocreate'));
                        end
                    catch
                        % Ignore errors when closing pool
                    end
                    
                    % Add a small delay before restarting
                    pause(5);
                end
            end
            
            % Update LOOAcc with final results for this fold
            LOOAcc(test_subj, :) = fold_acc_partial;
            
            % Update the last completed fold
            last_completed_fold = test_subj;
            
            % Update the full results file
            save(full_results_file, 'LOOAcc', 'last_completed_fold', 'all_valid_voxels', '-v7.3');
            
            % Add detailed summary report for this subject
            valid_voxel_count = sum(~isnan(fold_acc_partial));
            fprintf('\n===== SUBJECT %d SUMMARY =====\n', test_subj);
            fprintf('Total valid voxels with computed classification results: %d / %d (%.2f%%)\n', ...
                valid_voxel_count, total_voxels_to_process, 100*valid_voxel_count/total_voxels_to_process);
            fprintf('Total voxels valid across all subjects: %d / %d (%.2f%%)\n', ...
                length(valid_voxel_indices), total_voxels, 100*length(valid_voxel_indices)/total_voxels);
            
            if valid_voxel_count > 0
                mean_accuracy = nanmean(fold_acc_partial);
                min_accuracy = nanmin(fold_acc_partial(~isnan(fold_acc_partial)));
                max_accuracy = nanmax(fold_acc_partial(~isnan(fold_acc_partial)));
                
                fprintf('Classification accuracy: Mean=%.2f%%, Min=%.2f%%, Max=%.2f%%\n', ...
                    mean_accuracy, min_accuracy, max_accuracy);
                
                % Save accuracy histogram without displaying
                fig = figure('Visible', 'off');
                hist(fold_acc_partial(~isnan(fold_acc_partial)), 20);
                title(sprintf('Subject %d: Classification Accuracy Distribution', test_subj));
                xlabel('Accuracy (%)');
                ylabel('Number of Voxels');
                
                fig_filename = fullfile(output_dir, sprintf('Subject%d_AccuracyHistogram.png', test_subj));
                saveas(fig, fig_filename);
                fprintf('Saved accuracy histogram to: %s\n', fig_filename);
                close(fig);
            else
                fprintf('No valid voxels with classification results!\n');
            end
            
            fprintf('============================\n\n');
            
            % Delete checkpoint file after successful completion
            if exist(checkpoint_file, 'file')
                delete(checkpoint_file);
            end
            
        catch fold_err
            fprintf('Error processing test subject %d: %s\n', test_subj, fold_err.message);
            fprintf('Stack trace: %s\n', getReport(fold_err, 'extended'));
            
            % Save emergency file
            emergency_file = fullfile(output_dir, sprintf('LOO_testSubj%d_emergency.mat', test_subj));
            if exist('fold_acc_partial', 'var')
                save(emergency_file, 'LOOAcc', 'test_subj', 'fold_acc_partial', 'processed_voxels', '-v7.3');
            else
                save(emergency_file, 'LOOAcc', 'test_subj', '-v7.3');
            end
        end
    end
    
    %% Save final averaged results
    fprintf('\n==== Creating average accuracy map ====\n');
    
    % Calculate average across all LOO folds
    valid_folds = false(1, size(LOOAcc,1));
    for i = 1:size(LOOAcc,1)
        valid_folds(i) = sum(~isnan(LOOAcc(i,:))) > 0;
    end
    
    if any(valid_folds)
        avg_acc = nanmean(LOOAcc(valid_folds,:), 1);
        acc_map = reshape(avg_acc, [53, 63, 46]);
        
        % Print summary statistics for the final map
        valid_voxel_count = sum(~isnan(avg_acc));
        fprintf('Final results: %d valid folds averaged\n', sum(valid_folds));
        fprintf('Final accuracy map contains %d valid voxels (%.2f%% of total)\n', ...
            valid_voxel_count, 100*valid_voxel_count/(53*63*46));
        
        if valid_voxel_count > 0
            valid_accs = avg_acc(~isnan(avg_acc));
            fprintf('Accuracy statistics: Mean=%.2f%%, Median=%.2f%%, Min=%.2f%%, Max=%.2f%%\n', ...
                mean(valid_accs), median(valid_accs), min(valid_accs), max(valid_accs));
            
            % Save histogram without displaying
            fig = figure('Visible', 'off');
            hist(valid_accs, 20);
            title(sprintf('Final Accuracy Distribution - %s', decode_task));
            xlabel('Accuracy (%)');
            ylabel('Number of Voxels');
            
            fig_filename = fullfile(output_dir, 'Final_AccuracyHistogram.png');
            saveas(fig, fig_filename);
            close(fig);
        end
    else
        fprintf('Warning: No valid folds for averaging.\n');
        acc_map = nan(53, 63, 46);
    end
    
    % Save the final results
    save(fullfile(output_dir, 'LOO_final.mat'), 'LOOAcc', 'acc_map', 'all_valid_voxels', '-v7.3');
    fprintf('Saved final results to %s\n', fullfile(output_dir, 'LOO_final.mat'));
    
    % Save the average accuracy map
    if any(valid_folds) && sum(~isnan(avg_acc)) > 0
        save_brain_map(acc_map, fullfile(output_dir, 'loo_avg_accuracy'));
    end
end

%% Helper Functions

function ensure_parallel_pool(max_workers)
    % Function to ensure a parallel pool is running
    if isempty(gcp('nocreate'))
        num_workers = min(feature('numcores'), max_workers);
        fprintf('Starting new parallel pool with up to %d workers\n', num_workers);
        parpool('local', num_workers);
    else
        fprintf('Using existing parallel pool with %d workers\n', gcp('nocreate').NumWorkers);
    end
end

function save_brain_map(map_data, filename)
    try
        % Path to reference image and output directory specified explicitly
        reference_image_path = 'N:\Experimental_Data\Max Lobel\IAPS\fMRI Analysis\CSvCS_t_score_heatmap.img';
        output_directory = fileparts(filename);  % Output directory is the directory part of filename

        % Call ConvertMat2Img with these paths and the map data
        ConvertMat2Img(reference_image_path, map_data, output_directory, filename);
        fprintf('Successfully saved brain map: %s\n', filename);
    catch save_error
        fprintf('Error saving brain map %s: %s\n', filename, save_error.message);
    end
end