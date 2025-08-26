import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.image import resample_to_img
from nilearn import datasets

# Load the activation map (NIfTI file)
activation_map_path = "N:\\Experimental_Data\\Max Lobel\\Within VS Across Participants Comparison\\Spotlight Analysis\\Results\\Within Subjects\\UnpleasantNeutral\\UpNt_Beta2s.img"
activation_img = nib.load(activation_map_path)
activation_data = activation_img.get_fdata()

# Load the AAL3 atlas
aal_atlas = datasets.fetch_atlas_aal(version='SPM12')
aal_labels = aal_atlas.labels
aal_img = nib.load(aal_atlas.maps)

# Resample the AAL3 atlas to match the activation map
resampled_aal_img = resample_to_img(aal_img, activation_img, interpolation='nearest', force_resample=True)
resampled_aal_data = resampled_aal_img.get_fdata()

# Debugging: Print shapes to verify matching dimensions
print("Activation map shape:", activation_data.shape)
print("Resampled AAL3 atlas shape:", resampled_aal_data.shape)

# Debugging: Check unique values in resampled atlas
print("Unique values in resampled AAL3 data:", np.unique(resampled_aal_data))

# Initialize results storage
roi_results = []

# Set threshold value
threshold = 54  # Modify this value as needed

# Iterate over ROIs in AAL3
for roi_idx, roi_label in enumerate(aal_labels):
    roi_value = float(aal_atlas.indices[roi_idx])  # Get correct ROI value
    roi_mask = resampled_aal_data == roi_value
    voxel_count = np.sum(roi_mask)
    activated_voxels = activation_data[roi_mask]
    
    # Debugging: Check voxel count per ROI
    print(f"ROI: {roi_label}, Voxels in mask: {voxel_count}")
    
    if voxel_count > 0 and np.sum(activated_voxels > threshold) > 0:
        proportion_activated = np.sum(activated_voxels > threshold) / voxel_count
    else:
        proportion_activated = np.nan  # Use NaN to indicate no activation in this region
    
    if np.sum(activated_voxels > threshold) > 0:
        # Get the coordinates of voxels in this ROI
        roi_coords = np.where(roi_mask)
        # Get activation values for these coordinates
        roi_values = activation_data[roi_coords]
        # Find the index of maximum activation
        max_idx = np.argmax(roi_values)
        # Get the actual coordinates of the peak voxel
        peak_voxel_idx = (roi_coords[0][max_idx], 
                         roi_coords[1][max_idx], 
                         roi_coords[2][max_idx])
        peak_voxel_mni = nib.affines.apply_affine(activation_img.affine, peak_voxel_idx)
    else:
        peak_voxel_mni = (np.nan, np.nan, np.nan)
    
    if not np.isnan(peak_voxel_mni[0]):
        print(f"ROI: {roi_label}")
        print(f"Peak voxel coordinates: {peak_voxel_idx}")
        print(f"Peak voxel MNI: {peak_voxel_mni}")
        print(f"Activation value: {activation_data[peak_voxel_idx]}\n")
    
    roi_results.append([roi_label, proportion_activated, *peak_voxel_mni])

# Debugging: Check number of nonzero activation voxels
print("Number of nonzero voxels in activation map:", np.sum(activation_data > 0))

# Save results to CSV
roi_df = pd.DataFrame(roi_results, columns=['ROI', 'ProportionActivated', 'Peak_X', 'Peak_Y', 'Peak_Z'])
roi_df.to_csv("N:\\Experimental_Data\\Max Lobel\\Within VS Across Participants Comparison\\Spotlight Analysis\\Results\\Within Subjects\\UnpleasantNeutral\\UpNt_Beta2s_ROI_Activation_Results.csv", index=False)
print("ROI-based activation analysis complete. Results saved to ROI_Activation_Results.csv")