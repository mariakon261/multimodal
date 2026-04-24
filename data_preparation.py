# libraries import
import pandas as pd
import numpy as np
from pathlib import Path
import shutil
from PIL import Image

ground_truth_df = pd.read_csv('ISIC-2017_Test_v2_Part3_GroundTruth.csv')
metadata_df = pd.read_csv('ISIC-2017_Test_v2_Data_metadata.csv')


# this function counts how many images each category has. it returns a dictionary(key-value pairs) called 'totals'
def get_category_totals(df):
    totals = {
        'melanoma' : ((df['melanoma'] == 1 ) & (df['seborrheic_keratosis'] == 0)).sum(),
        'seborrheic_keratosis' : ((df['melanoma'] == 0 ) & (df['seborrheic_keratosis'] == 1)).sum(),
        'nevus' : ((df['melanoma'] == 0) & (df['seborrheic_keratosis'] == 0)).sum()
    }
    return totals
# prints each category name, alogn with the sum of images it contains
def print_category_totals(df):
    totals = get_category_totals(df)
    
    print(f"Melanoma : {totals['melanoma']} ")
    print(f"Seborrheic Keratosis : {totals['seborrheic_keratosis']} ")
    print(f"Nevus : {totals['nevus']} ")

# --- DATASET PREPARATION  ---
# selects 90 images per category, in order to create a balanced subset. returns a list with 270 image ids
def create_test_subset(df, sample_per_category=90):
    melanoma_ids = df[(df['melanoma'] == 1 ) & (df['seborrheic_keratosis'] == 0)]['image_id']
    seborrheic_keratosis_ids = df[(df['melanoma'] == 0 ) & (df['seborrheic_keratosis'] == 1)]['image_id']
    nevus_ids = df[(df['melanoma'] == 0) & (df['seborrheic_keratosis'] == 0)]['image_id']

    # Sampling with random_state=42 for reproducibility
    melanoma_subset = melanoma_ids.sample(n=sample_per_category, random_state=42)
    seborrheic_keratosis_subset = seborrheic_keratosis_ids.sample(n=sample_per_category, random_state=42)
    nevus_subset = nevus_ids.sample(n=sample_per_category, random_state=42)

    # return a list of 270 images(90 per category)
    return pd.concat([melanoma_subset, seborrheic_keratosis_subset, nevus_subset])

def prepare_final_dataset(ground_truth_df, metadata_df, selected_ids):
    # merge cvs on 'image_id'
    full_info = pd.merge(ground_truth_df, metadata_df, on='image_id', how='inner')
    
    # filter the 270 images
    final_df = full_info[full_info['image_id'].isin(selected_ids)].copy()
    
    # create a dignosis column in ths csv
    final_df['diagnosis'] = np.where(final_df['melanoma'] == 1, 'melanoma',
                            np.where(final_df['seborrheic_keratosis'] == 1, 'seborrheic keratosis', 
                            'nevus'))
    
    output_df = final_df[['image_id', 'age_approximate', 'sex', 'diagnosis']]
    output_df.to_csv('final_test_subset.csv', index=False)
    
    return final_df

# if the directory does not exist, it creates the output folder, where the copy of the 270 images will be placed
def create_output_folder(folder_name):
    path = Path(folder_name)
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)
        print(f"Folder '{folder_name}' created.")
    else:
        print(f"Folder '{folder_name}' already exists.")


# copies the 270 images from the main dataset folder, to the 'subset_photos' folder
def copy_selected_images(image_ids, source_folder, destination_folder):
    src_dir = Path(source_folder)
    dest_dir = Path(destination_folder)
    count = 0
    for img_id in image_ids:
        file_name = f"{img_id}.jpg"
        source_file = src_dir / file_name
        target_file = dest_dir / file_name
       
        if source_file.exists():
            shutil.copy2(source_file, target_file)
            count += 1
            
    print(f"Success: {count} images copied to {destination_folder}.")

# pre-process data -> resize, normalise the images
def preprocess_test_data(folder_name, size=(336, 336)):
    path = Path(folder_name)
    img_files = list(path.glob('*.jpg'))
    count = 0 

    for img_path in img_files:
        try:
            with Image.open(img_path) as img:
                # resize
                img_resized = img.resize(size)
                
                # normalise: scale pixels from [0,255] to [0,1] then back to [0,255] for saving
                img_array = np.array(img_resized).astype(np.float32) / 255.0
                img_array = (img_array * 255).astype(np.uint8)
                
                # save back as JPEG
                Image.fromarray(img_array).save(img_path)
                count += 1
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
    
    print(f"Success: {count} images resized to {size} and normalised.")
# main
if __name__ == "__main__":
    # print initial stats
    print_category_totals(ground_truth_df)
    
    # select 270 images
    selected_ids = create_test_subset(ground_truth_df)
    print(f"\n Will be using {len(selected_ids)} images for the subset.")

    # create the final mapping CSV
    final_test_df = prepare_final_dataset(ground_truth_df, metadata_df, selected_ids)
    
    # handle file operations
    ids_list = final_test_df['image_id'].tolist()
    create_output_folder('subset_photos')
    copy_selected_images(ids_list, 'ISIC-2017_Test_v2_Data', 'subset_photos')  
    
    # preprocess images for the AI model
    preprocess_test_data('subset_photos')
    
    