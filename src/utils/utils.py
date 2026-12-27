import ntpath
import os
import pandas as pd
import cv2
import supervision as sv
from PIL import Image 
import numpy as np

def save_crop_images(results, output_dir, original_csv_path, overwrite=False):
    """
    Save cropped images based on the detection bounding boxes.

    Args:
        results (list):
            Detection results containing image ID and detections.
        output_dir (str):
            Directory to save the cropped images.
        original_csv_path (str):
            Path to the original CSV file.
        overwrite (bool):
            Whether overwriting existing image folders. Default to False.
    Return:
        new_csv_path (str):
            Path to the new CSV file.
    """
    assert isinstance(results, list)

    # Read the original CSV file
    original_df = pd.read_csv(original_csv_path)

    # The dataset is flat, but annotations and detector paths may use
    # different separators. ntpath recognizes both '/' and '\' on any host.
    annotations = {}
    for row in original_df.itertuples(index=False):
        if pd.isna(row.path):
            continue
        name = ntpath.basename(row.path)
        annotation = (row.classification, row.label)
        if name in annotations and annotations[name] != annotation:
            raise ValueError(f"Conflicting annotations for {name}")
        annotations[name] = annotation

    # Prepare a list to store new records for the new CSV
    new_records = []
    
    os.makedirs(output_dir, exist_ok=True)
    with sv.ImageSink(target_dir_path=output_dir, overwrite=overwrite) as sink:
        for entry in results:
            image_name = ntpath.basename(entry["img_id"])
            if image_name not in annotations:
                continue
            classification_id, classification_name = annotations[image_name]
            detections = entry["detections"]
            for i, (xyxy, cat) in enumerate(zip(detections.xyxy, detections.class_id)):
                cropped_img = sv.crop_image(
                    image=np.array(Image.open(entry["img_id"]).convert("RGB")), xyxy=xyxy
                )
                new_img_name = f"{int(cat)}_{i}_{image_name}"
                sink.save_image(
                    image=cv2.cvtColor(cropped_img, cv2.COLOR_RGB2BGR),
                    image_name=new_img_name
                )
                new_records.append({
                    'path': new_img_name,
                    'classification': classification_id,
                    'label': classification_name
                })

    # Create a DataFrame from the new records
    new_df = pd.DataFrame(new_records)

    # Define the path for the new CSV file
    stem = ntpath.splitext(ntpath.basename(original_csv_path))[0]
    new_file_name = f"{stem}_cropped.csv"
    new_csv_path = os.path.join(output_dir, new_file_name)

    # Save the new DataFrame to CSV
    new_df.to_csv(new_csv_path, index=False)

    return new_csv_path

