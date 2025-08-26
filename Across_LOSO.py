import os
import numpy as np
import scipy.io as sio                                  #for loading .mat files
import nibabel as nib                                   #Using this instead of ConvertMat2Img2
from nilearn.input_data import NiftiSpheresMasker       #for extracting sphere data
from sklearn.svm import SVC                             #SVM classifier
from sklearn.model_selection import StratifiedKFold     #for k-fold cross-validation
from sklearn.preprocessing import StandardScaler        #z-scoring data
from joblib import Parallel, delayed                    #for parallel processing
from statsmodels.stats.multitest import fdrcorrection   #for FDR correction
import pickle                                           #for checkpoint saves
import warnings                                         #Suppress unnecessary warnings
from scipy.stats import norm                            #for statistical calculations
import multiprocessing
import matplotlib.pyplot as plt



ROI_radius = 6
MAX_WORKERS = 6
NUM_SUBJECTS = 20
MIN_TRAIN_SUBJECTS = 5
BATCH_SIZE = 1000
mainpath = r'N:\Experimental_Data\Max Lobel\IAPS\fMRI Analysis\Decoding Analysis\BetaS2LSS_Output\Reshaped Files'
pl_nt_output_dir = r'N:\Experimental_Data\Max Lobel\Within VS Across Participants Comparison\Spotlight Analysis\Results\LOSO\PleasantNeutral'
up_nt_output_dir = r'N:\Experimental_Data\Max Lobel\Within VS Across Participants Comparison\Spotlight Analysis\Results\LOSO\UnpleasantNeutral'


#Checking the existing directories, create if not present
os.makedirs(pl_nt_output_dir, exist_ok = True)
os.makedirs(up_nt_output_dir, exist_ok = True)

#Calculating voxel offsets within the ROI radius
voxel_offset = int(np.ceil(ROI_radius/3.0))
offset_x, offset_y, offset_z = np.meshgrid(np.arange(-voxel_offset, voxel_offset+1), np.arange(-voxel_offset, voxel_offset+1), np.arange(-voxel_offset, voxel_offset+1))
offset_x = offset_x.flatten()
offset_y = offset_y.flatten()
offset_z = offset_z.flatten()
offset_dist = np.sqrt(offset_x**2 + offset_y**2 + offset_z**2) * 3
valid_offsets = offset_dist <= ROI_radius
offset_x = offset_x[valid_offsets]
offset_y = offset_y[valid_offsets]
offset_z = offset_z[valid_offsets]

# Helper functions
def process_voxel(voxel_idx, valid_voxel_indices_set, offset_x, offset_y, offset_z, all_condition1_data, all_condition2_data, test_subj_idx0, NUM_SUBJECTS, MIN_TRAIN_SUBJECTS):
    try:
        # 1) center voxel -> (x,y,z)
        x, y, z = np.unravel_index(int(voxel_idx), (53, 63, 46))

        # 2) candidate ROI coords
        roi_x = x + offset_x
        roi_y = y + offset_y
        roi_z = z + offset_z

        valid = (
            (roi_x >= 0) & (roi_x < 53) &
            (roi_y >= 0) & (roi_y < 63) &
            (roi_z >= 0) & (roi_z < 46)
        )
        roi_x = roi_x[valid]; roi_y = roi_y[valid]; roi_z = roi_z[valid]

        # 3) ROI linear indices (0-based)
        roi_lin = np.ravel_multi_index((roi_x, roi_y, roi_z), (53, 63, 46))

        # 4) intersect with "valid across ALL subjects"
        roi_valid = [idx for idx in roi_lin if idx in valid_voxel_indices_set]
        if not roi_valid:
            return np.nan

        # 5) test-subject data (voxels x trials -> samples x features)
        A_test = all_condition1_data[test_subj_idx0][roi_valid, :].T
        B_test = all_condition2_data[test_subj_idx0][roi_valid, :].T
        if A_test.size == 0 or B_test.size == 0:
            return np.nan

        X_test = np.vstack([A_test, B_test])
        y_test = np.concatenate([np.ones(A_test.shape[0]), -np.ones(B_test.shape[0])])

        # 6) build training set from other subjects
        Xc1, Xc2 = [], []
        used = 0
        for tr in range(NUM_SUBJECTS):
            if tr == test_subj_idx0:
                continue
            At = all_condition1_data[tr]; Bt = all_condition2_data[tr]
            if At is None or Bt is None:
                continue
            a_roi = At[roi_valid, :].T
            b_roi = Bt[roi_valid, :].T
            if a_roi.size == 0 or b_roi.size == 0:
                continue
            Xc1.append(a_roi); Xc2.append(b_roi)
            used += 1

        if used < MIN_TRAIN_SUBJECTS:
            return np.nan

        X_train_c1 = np.vstack(Xc1)
        X_train_c2 = np.vstack(Xc2)
        X_train = np.vstack([X_train_c1, X_train_c2])
        y_train = np.concatenate([np.ones(X_train_c1.shape[0]), -np.ones(X_train_c2.shape[0])])

        # 7) per-fold standardization (fit on train only)
        mean_ = X_train.mean(axis=0)
        std_ = X_train.std(axis=0)
        std_[std_ == 0] = 1.0
        X_train_z = (X_train - mean_) / std_
        X_test_z  = (X_test  - mean_) / std_

        # 8) linear SVM and accuracy
        clf = SVC(kernel='linear', C=1)
        clf.fit(X_train_z, y_train)
        acc = 100.0 * (clf.predict(X_test_z) == y_test).mean()
        print()

        return float(acc)

    except Exception:
        return np.nan

def save_brain_map(map_data, filename, REFERENCE_IMAGE_PATH=None):
        try:
            if REFERENCE_IMAGE_PATH is not None and os.path.isfile(REFERENCE_IMAGE_PATH):
                ref_img = nib.load(REFERENCE_IMAGE_PATH)
                affine = ref_img.affine
                header = ref_img.header
            else:
                # Fallback affine: 3mm isotropic, origin at 0
                affine = np.diag([3.0, 3.0, 3.0, 1.0])
                header = None

            img = nib.Nifti1Image(map_data.astype(np.float32), affine, header=header)
            nib.save(img, filename + ".nii.gz")
            print(f"Successfully saved brain map: {filename}.nii.gz")
        except Exception as e:
            print(f"Error saving brain map {filename}: {e}")

decode_task = ["Pl_vs_Nt", "Up_vs_Nt"]
for task in decode_task:

    if task == "Pl_vs_Nt":
        print("Processing Pleasant vs Neutral \n")
        output_dir = pl_nt_output_dir
        condition_1= 'Pleasant'
        condition_2 = 'Neutral'
    else:
        print("Processing Unpleasant vs Neutral \n")
        output_dir = up_nt_output_dir
        condition_1= 'Unpleasant'
        condition_2 = 'Neutral'

    full_results_file = os.path.join(output_dir, "LOSO_full_results.mat")

    if os.path.isfile(full_results_file):
        print("Found existing results file. Loading to resume processing : \n")
        data = sio.loadmat(full_results_file)
        LOSOAcc = data["LOSOAcc"]
        last_completed_fold = int(np.squeeze(data["last_completed_fold"]))
        start_fold = last_completed_fold + 1
        print(f"Resuming LOSO fold from {start_fold}\n")
    else:
        LOSOAcc = np.full((NUM_SUBJECTS, 53*63*46), np.nan)
        last_completed_fold = 0
        start_fold = 1

    print(f"Loading data for {condition_1} vs {condition_2}: \n")
    all_condition1_data = [None] * NUM_SUBJECTS
    all_condition2_data = [None] * NUM_SUBJECTS

    for subject in range(1, NUM_SUBJECTS+1):
        try:
            if task == "Pl_vs_Nt":
                condition1_file = os.path.join(mainpath, f'Pl{subject}.mat')
                condition1_data = sio.loadmat(condition1_file)
                all_condition1_data[subject-1] = condition1_data['Pl']
            else:
                condition1_file = os.path.join(mainpath, f'Up{subject}.mat')
                condition1_data = sio.loadmat(condition1_file)
                all_condition1_data[subject-1] = condition1_data['Up']
            
            condition2_file = os.path.join(mainpath, f'Nt{subject}.mat')
            condition2_data = sio.loadmat(condition2_file)
            all_condition2_data[subject-1] = condition2_data['Nt']

            print(f"Loaded data for Subject {subject}\n")
            
        except Exception as e:
            print(f"Error loading data for Subject {subject}: {e}\n")
            all_condition1_data[subject-1] = None
            all_condition2_data[subject-1] = None
            continue

    print("Finding valid voxels across all the subjects \n")
    total_voxels = 53*63*46

    #Finding the subjects with valid data
    valid_subjects = []
    for subject in range(1, NUM_SUBJECTS+1):
        if all_condition1_data[subject-1] is not None and all_condition2_data[subject-1] is not None:
            valid_subjects.append(subject)

    print(f"Found {len(valid_subjects)} subjects with valid data \n")

    if len(valid_subjects) ==0:
        print("No valid subjects found. Exiting the analysis.\n")
        continue

    all_valid_voxels = np.ones((total_voxels,), dtype=bool)

    for subject in valid_subjects:
        subject_valid_mask = (~np.isnan(all_condition1_data[subject-1]).any(axis=1)) & (~np.isnan(all_condition2_data[subject-1]).any(axis=1))
        all_valid_voxels &= subject_valid_mask

        print(f'Subject {subject} with valid voxels: {np.sum(subject_valid_mask)} has {np.sum(all_valid_voxels)} voxels across all the subjects\n')

    valid_voxel_indices = np.where(all_valid_voxels)[0]
    valid_voxel_indices_set = set(valid_voxel_indices.tolist())

    print(f"\nFound {len(valid_voxel_indices)} voxels "
      f"({100 * len(valid_voxel_indices) / total_voxels:.2f}% of total) "
      "with valid data across all subjects")
          
    for test_subj in range(start_fold, NUM_SUBJECTS + 1):
        try:
            print(f"\n==== Leave-One-Out: Using Subject {test_subj} as test data ====")

            ts = test_subj - 1  # 0-based
            if all_condition1_data[ts] is None or all_condition2_data[ts] is None:
                print(f"Subject {test_subj} has no data, skipping...")
                continue

            # test subject valid in first column & globally valid
            a = all_condition1_data[ts]; b = all_condition2_data[ts]
            test_valid_mask = (~np.isnan(a[:, 0])) & (~np.isnan(b[:, 0])) & all_valid_voxels
            test_valid_indices = np.where(test_valid_mask)[0]
            total_voxels_to_process = int(test_valid_indices.size)

            print(f"Found {total_voxels_to_process} valid voxels for test subject {test_subj} "
                f"that are also valid across all subjects")

            # checkpoint (MATLAB .mat for continuity)
            checkpoint_file = os.path.join(output_dir, f"LOSO_testSubj{test_subj}_checkpoint.mat")
            if os.path.isfile(checkpoint_file):
                chk = sio.loadmat(checkpoint_file)
                processed_voxels = chk['processed_voxels'].astype(bool).ravel()
                fold_acc_partial = chk['fold_acc_partial'].ravel()
                print(f"Found checkpoint. {int(processed_voxels.sum())} voxels already processed for test subject {test_subj}")
            else:
                processed_voxels = np.zeros(total_voxels_to_process, dtype=bool)
                fold_acc_partial = np.full(total_voxels, np.nan, dtype=np.float32)

            # remaining positions in test_valid_indices
            voxels_to_process_pos = np.where(~processed_voxels)[0]
            num_remaining = int(voxels_to_process_pos.size)
            print(f"Processing {num_remaining} remaining voxels for test subject {test_subj}")

            if num_remaining == 0:
                print(f"All voxels already processed for Subject {test_subj}. Moving to next subject.")
                LOSOAcc[test_subj - 1, :] = fold_acc_partial
                sio.savemat(full_results_file, {
                    'LOSOAcc': LOSOAcc,
                    'last_completed_fold': np.array([[test_subj]], dtype=np.int32),
                    'all_valid_voxels': all_valid_voxels.astype(np.uint8)
                })
                continue

            num_batches = int(np.ceil(num_remaining / BATCH_SIZE))
            for batch in range(num_batches):
                start_idx = batch * BATCH_SIZE
                end_idx = min((batch + 1) * BATCH_SIZE, num_remaining)
                print(f"Processing batch {batch+1}/{num_batches} (voxels {start_idx+1} to {end_idx}) for test subject {test_subj}")

                # map batch positions -> actual voxel indices (0-based in full brain)
                current_pos = voxels_to_process_pos[start_idx:end_idx]
                current_batch = test_valid_indices[current_pos]

                # process in parallel
                results = Parallel(n_jobs=min(MAX_WORKERS, os.cpu_count() or 1))(
                    delayed(process_voxel)(
                        int(v_idx),
                        valid_voxel_indices_set,
                        offset_x, offset_y, offset_z,
                        all_condition1_data, all_condition2_data,
                        ts, NUM_SUBJECTS, MIN_TRAIN_SUBJECTS
                    ) for v_idx in current_batch
                )

                # update state
                processed_voxels[current_pos] = True
                for k, v_idx in enumerate(current_batch):
                    acc = results[k]
                    if not np.isnan(acc):
                        fold_acc_partial[int(v_idx)] = acc

                # save checkpoint after each batch
                sio.savemat(checkpoint_file, {
                    'processed_voxels': processed_voxels.astype(np.uint8),
                    'fold_acc_partial': fold_acc_partial.astype(np.float32),
                    'test_subj': np.array([[test_subj]], dtype=np.int32)
                })

            # ==== fold summary & save, like MATLAB ====
            LOSOAcc[test_subj - 1, :] = fold_acc_partial
            last_completed_fold = test_subj

            sio.savemat(full_results_file, {
                'LOSOAcc': LOSOAcc,
                'last_completed_fold': np.array([[last_completed_fold]], dtype=np.int32),
                'all_valid_voxels': all_valid_voxels.astype(np.uint8)
            })

            # Subject summary
            valid_voxel_count = int(np.sum(~np.isnan(fold_acc_partial)))
            print(f"\n===== SUBJECT {test_subj} SUMMARY =====")
            print(f"Total valid voxels with computed classification results: "
                f"{valid_voxel_count} / {total_voxels_to_process} "
                f"({100*valid_voxel_count/total_voxels_to_process:.2f}%)")
            print(f"Total voxels valid across all subjects: "
                f"{len(valid_voxel_indices)} / {total_voxels} "
                f"({100*len(valid_voxel_indices)/total_voxels:.2f}%)")

            if valid_voxel_count > 0:
                mean_accuracy = float(np.nanmean(fold_acc_partial))
                min_accuracy = float(np.nanmin(fold_acc_partial[~np.isnan(fold_acc_partial)]))
                max_accuracy = float(np.nanmax(fold_acc_partial[~np.isnan(fold_acc_partial)]))
                print(f"Classification accuracy: Mean={mean_accuracy:.2f}%, "
                    f"Min={min_accuracy:.2f}%, Max={max_accuracy:.2f}%")

                # Save histogram (no display), like MATLAB's fig save
                fig = plt.figure(figsize=(6,4))
                plt.hist(fold_acc_partial[~np.isnan(fold_acc_partial)], bins=20)
                plt.title(f"Subject {test_subj}: Classification Accuracy Distribution")
                plt.xlabel("Accuracy (%)")
                plt.ylabel("Number of Voxels")
                fig_filename = os.path.join(output_dir, f"Subject{test_subj}_AccuracyHistogram.png")
                plt.savefig(fig_filename, dpi=150, bbox_inches='tight')
                plt.close(fig)
                print(f"Saved accuracy histogram to: {fig_filename}")
            else:
                print("No valid voxels with classification results!")

            print("============================\n")

            # Delete checkpoint file after successful completion
            try:
                if os.path.isfile(checkpoint_file):
                    os.remove(checkpoint_file)
            except Exception:
                pass

        except Exception as fold_err:
            print(f"Error processing test subject {test_subj}: {fold_err}")

            # Save emergency file (mirror MATLAB behavior)
            emergency_file = os.path.join(output_dir, f"LOSO_testSubj{test_subj}_emergency.mat")
            payload = {'LOSOAcc': LOSOAcc, 'test_subj': np.array([[test_subj]], dtype=np.int32)}
            if 'fold_acc_partial' in locals():
                payload['fold_acc_partial'] = fold_acc_partial.astype(np.float32)
            if 'processed_voxels' in locals():
                payload['processed_voxels'] = processed_voxels.astype(np.uint8)
            sio.savemat(emergency_file, payload)
        
    print("\n==== Creating average accuracy map ====")

    # Valid folds = rows with at least one non-NaN voxel
    valid_folds = np.any(~np.isnan(LOSOAcc), axis=1)

    if np.any(valid_folds):
        avg_acc = np.nanmean(LOSOAcc[valid_folds, :], axis=0)           
        acc_map = avg_acc.reshape((53, 63, 46))

        # Summary stats
        valid_voxel_count = int(np.sum(~np.isnan(avg_acc)))
        print(f"Final results: {int(np.sum(valid_folds))} valid folds averaged")
        print(f"Final accuracy map contains {valid_voxel_count} valid voxels "
            f"({100*valid_voxel_count/(53*63*46):.2f}% of total)")

        if valid_voxel_count > 0:
            valid_accs = avg_acc[~np.isnan(avg_acc)]
            print(f"Accuracy statistics: Mean={np.mean(valid_accs):.2f}%, "
                f"Median={np.median(valid_accs):.2f}%, "
                f"Min={np.min(valid_accs):.2f}%, Max={np.max(valid_accs):.2f}%")

            # Save histogram (no display)
            fig = plt.figure(figsize=(6,4))
            plt.hist(valid_accs, bins=20)
            plt.title(f"Final Accuracy Distribution - {task}")
            plt.xlabel("Accuracy (%)")
            plt.ylabel("Number of Voxels")
            fig_filename = os.path.join(output_dir, "Final_AccuracyHistogram.png")
            plt.savefig(fig_filename, dpi=150, bbox_inches="tight")
            plt.close(fig)
    else:
        print("Warning: No valid folds for averaging.")
        avg_acc = np.full(53*63*46, np.nan, dtype=np.float32)
        acc_map = avg_acc.reshape((53, 63, 46))

   
    final_mat_path = os.path.join(output_dir, "LOSO_final.mat")
    sio.savemat(final_mat_path, {
        "LOSOAcc": LOSOAcc,
        "acc_map": acc_map,
        "all_valid_voxels": all_valid_voxels.astype(np.uint8),
    })
    print(f"Saved final results to {final_mat_path}")

    # Only write NIfTI if we have any valid values
    if np.any(valid_folds) and np.sum(~np.isnan(avg_acc)) > 0:
        REFERENCE_IMAGE_PATH = r"N:\Experimental_Data\Max Lobel\Lihan Cui - Fear Conditioning Project\CSvCS_t_score_heatmap.img"
        save_brain_map(acc_map, os.path.join(output_dir, "LOSO_avg_accuracy"), REFERENCE_IMAGE_PATH)


