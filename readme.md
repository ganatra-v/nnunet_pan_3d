In order to reproduce the results on the Pancreas CT dataset - 

1. Clone the repository.
2. Create your preferred virtual environment. The install the nnUNetv2 package locally by running `pip install -e .`
2. Prepare the dataset for training via the `prep_dataset.py` file. run `python prep_data.py --input_dir <path to dataset> --output_dir <path to nnUNet_raw>`. Use the flag `--five_class` if you want to run 5-channel segmentation. This should populate the nnUNet_raw path with the data.
3. TODO - Add details about running experiment