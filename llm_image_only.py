import pandas as pd
import ollama
from pathlib import Path

def run_image_only_prompt():
    csv_path = 'final_test_subset.csv'
    images_folder = Path('subset_photos')
    output_filename = 'results_scenario_a.csv'

    if not Path(csv_path).exists():
        print(f'Error. File {csv_path} was not found.')
        return

    df = pd.read_csv(csv_path)

    if Path(output_filename).exists():
        existing_df = pd.read_csv(output_filename)
        done_ids = set(existing_df[existing_df['prediction_image_only'].notna()]['image_id'])
        print(f"Resuming — {len(done_ids)} images already done, skipping them.")
    else:
        done_ids = set()

    total_images = len(df)

    prompt = (
        'You are a skin lesion classifier. You are provided with a dermoscopic image. '
        'Classify this lesion image into one of the following categories: melanoma, nevus, '
        'or seborrheic keratosis. Return only the category name, without any explanation.'
    )

    print(f"--- Start: Scenario A (Image-Only) ---")
    print(f"Total images: {total_images}")

    for idx, row in df.iterrows():
        img_id = row['image_id']

        if img_id in done_ids:
            print(f"{idx + 1}/{total_images} - {img_id}: already done, skipping")
            continue

        img_path = images_folder / f"{img_id}.jpg"

        if not img_path.exists():
            df.at[idx, 'prediction_image_only'] = 'file_not_found'
            print(f"{idx + 1}/{total_images} - {img_id}: file not found")
        else:
            try:
                response = ollama.generate(
                    model='llava',
                    prompt=prompt,
                    images=[str(img_path.absolute())]
                )

                prediction = response['response'].strip().lower().replace(".", "")

                if prediction in {'melanoma', 'nevus', 'seborrheic keratosis'}:
                    final_prediction = prediction
                else:
                    if 'melanoma' in prediction:
                        final_prediction = 'melanoma'
                    elif 'seborrheic keratosis' in prediction:
                        final_prediction = 'seborrheic keratosis'
                    elif 'nevus' in prediction:
                        final_prediction = 'nevus'
                    else:
                        final_prediction = 'unknown'

                df.at[idx, 'prediction_image_only'] = final_prediction
                print(f"{idx + 1}/{total_images} - {img_id}: {final_prediction}")

            except Exception as e:
                df.at[idx, 'prediction_image_only'] = 'error'
                print(f"{idx + 1}/{total_images} - {img_id}: error - {e}")

        df.to_csv(output_filename, index=False)

    print(f"\nResults saved in '{output_filename}'.")

if __name__ == "__main__":
    run_image_only_prompt()