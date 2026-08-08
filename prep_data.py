from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
from typing import List, Tuple
import pandas as pd
import nibabel as nib
import numpy as np


def parse_args() -> argparse.Namespace:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Prepare pancreas CT data for nnU-Net v2")
    parser.add_argument(
        "--input_dir",
        type=str,
        default=os.path.join(script_dir, "data", "pancreas_ct"),
        help="Directory containing the source data (expected to have train/ and optional validation/ subfolders)",
    )
    default_output = os.environ.get("nnUNet_raw", os.path.join(script_dir, "data", "nnUNet_raw"))
    parser.add_argument(
        "--output_root",
        type=str,
        default=default_output,
        help="Root directory where nnU-Net raw datasets will be created",
    )
    parser.add_argument("--dataset-id", type=int, default=999, help="Three-digit dataset ID (e.g. 999)")
    parser.add_argument("--dataset-name", default="PancreasCT", help="Dataset name used in the output folder")
    parser.add_argument('--five_class', action='store_true', help='Use 5-class labels (background, pancreas, lesion_subtypes_0, lesion_subtypes_1, lesion_subtypes_2) instead of 3-class labels (background, pancreas, lesion_subtypes_0)')
    return parser.parse_args()


def find_cases(source_dir: str) -> List[Tuple[str, str, str]]:
    cases: List[Tuple[str, str, str]] = []
    for image_path in sorted(glob.glob(os.path.join(source_dir, "**", "*_0000.nii.gz"), recursive=True)):
        basename = os.path.basename(image_path)
        tumour_subtype = int(os.path.basename(os.path.dirname(image_path)).replace("subtype", "").strip())
        case_id = basename[: -len("_0000.nii.gz")]
        label_path = os.path.join(os.path.dirname(image_path), f"{case_id}.nii.gz")
        if os.path.exists(label_path):
            cases.append((case_id, image_path, label_path, tumour_subtype))
    return cases


def write_dataset_json_3_cls(output_dir: str, num_training_cases: int, dataset_name: str) -> None:
    dataset_json = {
        "channel_names": {"0": "CT"},
        "labels": {"background": 0, "pancreas": 1, "lesion_subtypes_0": 2},
        "numTraining": num_training_cases,
        "file_ending": ".nii.gz",
        "name": dataset_name,
        "overwrite_image_reader_writer": "SimpleITKIO",
    }
    json_path = os.path.join(output_dir, "dataset.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(dataset_json, f, indent=2)
        f.write("\n")

def write_dataset_json_5_cls(output_dir: str, num_training_cases: int, dataset_name: str) -> None:
    dataset_json = {
        "channel_names": {"0": "CT"},
        "labels": {"background": 0, "pancreas": 1, "lesion_subtypes_0": 2, "lesion_subtypes_1": 3, "lesion_subtypes_2": 4},
        "numTraining": num_training_cases,
        "file_ending": ".nii.gz",
        "name": dataset_name,
        "overwrite_image_reader_writer": "SimpleITKIO",
    }
    json_path = os.path.join(output_dir, "dataset.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(dataset_json, f, indent=2)
        f.write("\n")



def prepare_dataset(input_dir: str, output_root: str, dataset_id: int, dataset_name: str, five_class: bool) -> str:
    train_dir = os.path.join(input_dir, "train")
    if not os.path.exists(train_dir):
        train_dir = input_dir

    validation_dir = os.path.join(input_dir, "validation")
    if not os.path.exists(validation_dir):
        validation_dir = None

    training_cases = find_cases(train_dir)
    if not training_cases:
        raise FileNotFoundError(f"No training cases found under {train_dir}")

    dataset_folder = os.path.join(output_root, f"Dataset{dataset_id:03d}_{dataset_name}")
    images_tr = os.path.join(dataset_folder, "imagesTr")
    labels_tr = os.path.join(dataset_folder, "labelsTr")
    images_ts = os.path.join(dataset_folder, "imagesTs")
    labels_ts = os.path.join(dataset_folder, "labelsTs")

    os.makedirs(images_tr, exist_ok=True)
    os.makedirs(labels_tr, exist_ok=True)
    os.makedirs(images_ts, exist_ok=True)
    os.makedirs(labels_ts, exist_ok=True)
    
    subtype_mapping = {}
    train = []
    val = []
    
    for case_id, image_path, label_path, tumour_subtype in training_cases:        
        shutil.copyfile(image_path, os.path.join(images_tr, f"{case_id}_0000.nii.gz"))
        # read label file
        labels = nib.load(label_path).get_fdata()

        tumour_label = tumour_subtype + 2
        labels[labels == 2] = tumour_label

        # save modified label file
        labels = labels.astype(np.uint8)
        nib.save(nib.Nifti1Image(labels, affine=nib.load(label_path).affine), os.path.join(labels_tr, f"{case_id}.nii.gz"))
        # shutil.copyfile(label_path, os.path.join(labels_tr, f"{case_id}.nii.gz"))
        subtype_mapping[case_id] = tumour_subtype
        train.append(case_id)
    
    test_cases = find_cases(validation_dir)
    for case_id, image_path, label_path, tumour_subtype in test_cases:
        shutil.copyfile(image_path, os.path.join(images_tr, f"{case_id}_0000.nii.gz"))
        # read label file
        labels = nib.load(label_path).get_fdata()
        tumour_label = tumour_subtype + 2
        labels[labels == 2] = tumour_label
        # save modified label file
        labels = labels.astype(np.uint8)
        nib.save(nib.Nifti1Image(labels, affine=nib.load(label_path).affine), os.path.join(labels_tr, f"{case_id}.nii.gz"))
        # shutil.copyfile(label_path, os.path.join(labels_tr, f"{case_id}.nii.gz"))
        subtype_mapping[case_id] = tumour_subtype
        val.append(case_id)
    subtypes_json_path = os.path.join(dataset_folder, "subtypes.json")
    with open(subtypes_json_path, "w") as f:
        json.dump(subtype_mapping, f)
    
    splits_path = os.path.join(dataset_folder, "splits_final.json")
    splits = [{"train": train, "val": val}]
    with open(splits_path, "w") as f:
        json.dump(splits, f, indent=4)
        
    if five_class:
        write_dataset_json_5_cls(dataset_folder, len(training_cases) + len(test_cases), dataset_name)
    else:
        write_dataset_json_3_cls(dataset_folder, len(training_cases) + len(test_cases), dataset_name)
    
    


    return dataset_folder


def main() -> None:
    args = parse_args()
    input_dir = os.path.abspath(args.input_dir)
    output_root = os.path.abspath(args.output_root)
    os.makedirs(output_root, exist_ok=True)

    dataset_folder = prepare_dataset(input_dir, output_root, args.dataset_id, args.dataset_name, args.five_class)
    print(f"Prepared dataset at: {dataset_folder}")
    images_tr_dir = os.path.join(dataset_folder, "imagesTr")
    num_cases = len(glob.glob(os.path.join(images_tr_dir, "*_0000.nii.gz")))
    print(f"Training cases: {num_cases}")


if __name__ == "__main__":
    main()
