In this Folder are 3 different Python files:

| File                 | Description                                                         |
| -------------------- | ------------------------------------------------------------------- |
| train_ToF_CNN.py     | Preprocessing, Training, Quantization of a Model with a dataset.    |
| test_live_demo.py    | Enables a live analysis of the ToF Data from the MCU                |
| test_random_frame.py | Pulls a random Frame from the dataset and displayes an interference |

### Requirements:

train_ToF_CNN.py
    - virtual environment (from requirements_tof_cnn.txt) set up
    - dataset as .csv file

test_live_demo.py
    - virtual environment (from requirements_tof_cnn.txt) set up
    - ToF-Data transfer via UART / COM7 from the MCU
    - model as .tflite

test_random_frame.py
    - virtual environment (from requirements_tof_cnn.txt) set up
    - dataset as .csv file
    - model as .tflite

The both test files are standalone and can be used with every model that can handle the tof data as input.
### Dataset
The dataset needs to be in the same directory as the python files. Its format is the following:

timestamp,label,px_0,px_1, ... ,px_63

The dataset gets split into 80% Trainingsdata and 20% validation data for training only.
### Functions
train_ToF_CNN.py implements some functions that can be used independently.

python train_ToF_CNN.py


| Usage                               | Description                                                                           |
| ----------------------------------- | ------------------------------------------------------------------------------------- |
| python train_ToF_CNN.py             | Calls the whole Routine: Training, Evaluation, Benchmark, Export, Quantization        |
| python train_ToF_CNN.py --train     | Only calls the training loop<br>- Needs the dataset                                   |
| python train_ToF_CNN.py --quantize  | Only calls the quantization loop for Model/tof_cnn_model.keras<br>- Needs the dataset |
| python train_ToF_CNN.py --benchmark | Only calls the benchmark loop for Model/tof_cnn_model.keras<br>- Needs the dataset    |
