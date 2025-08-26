    % Save the average accuracy map
if any(valid_folds) && sum(~isnan(avg_acc)) > 0
    save_brain_map(acc_map, fullfile(output_dir, 'loo_avg_accuracy'));
end

function save_brain_map(map_data, filename)
    try
        % Path to reference image and output directory specified explicitly
        reference_image_path = 'N:\Experimental_Data\Max Lobel\IAPS\fMRI Analysis\Decoding Analysis\Select_ROI_Analysis\V1\PleasantNeutral\S18_weight_map.img';
        output_directory = fileparts(filename);  % Output directory is the directory part of filename

        % Call ConvertMat2Img with these paths and the map data
        ConvertMat2Img(reference_image_path, map_data, output_directory, filename);
        fprintf('Successfully saved brain map: %s\n', filename);
    catch save_error
        fprintf('Error saving brain map %s: %s\n', filename, save_error.message);
    end
end