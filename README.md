Master Thesis Code Repository
This repository contains the Python code developed for my master thesis on Remaining Useful Life (RUL) prediction for turbofan engines using the NASA C-MAPSS dataset.
Dataset
The code was developed using the NASA Turbofan Engine Degradation Simulation Dataset (C-MAPSS).
You can download the dataset archive from the NASA Prognostics Data Repository:
https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
After downloading the archive, extract the files and place the dataset files in a local folder on your computer.
The code uses the following files for each subset:
	•	train_FD001.txt, test_FD001.txt, RUL_FD001.txt
	•	train_FD002.txt, test_FD002.txt, RUL_FD002.txt
	•	train_FD003.txt, test_FD003.txt, RUL_FD003.txt
	•	train_FD004.txt, test_FD004.txt, RUL_FD004.txt
Important setup step
Before running the scripts, you must update the dataset path in the code.
In the Python file, change the value of:
DIR_PATH = '/your/local/path/to/the/dataset/'
so that it points to the folder where you extracted the dataset files.
For example:
DIR_PATH = '/Users/yourname/Documents/Master Thesis/archive/'

Project purpose
The repository includes code for:
	•	data loading and preprocessing
	•	RUL target construction
	•	feature engineering
	•	subset-specific sensor filtering
	•	engine-based train/validation split
	•	Linear Regression and Random Forest modelling
	•	model evaluation with RMSE, MAE, R², NASA score, and RUL-band analysis
Notes
	•	The dataset is not included in this repository due to file size limitations.
	•	Only the code is provided here.
	•	The experiments were carried out on the FD001, FD002, FD003, and FD004 subsets of the NASA C-MAPSS dataset.
Author
Cristiana Marina Bosca
