# Problem Set 02: Bank Term Deposit Prediction

## Objective
Develop a predictive machine learning model using **Logistic Regression** to determine whether a bank customer will subscribe to a term deposit based on their past banking behavior and demographic data.


## Dataset
- **Total Records:** 45,211 customers
- **Attributes:** 17 features (e.g., age, job, marital status, education, balance, housing loan, contact duration)
- **Classes:** `yes` (Subscribed), `no` (Did not subscribe)
- **Source:** Bank Marketing Data Set (Portuguese banking institution)
- **Download:** [Google Drive Dataset](https://drive.google.com/file/d/18KwSR9aVTZRNaOVF76VE9USSEkqnYzzQ/view?usp=sharing)


## Approach & Methodology

### 1. Data Preprocessing
- **Separation:** The original dataset was structured with semicolon (`;`) separators, which were properly parsed during data loading.
- **Target Encoding:** The categorical target variable `y` was mapped to binary integers (`0` for no, `1` for yes).
- **Automated Pipeline Handling:**
  - **Numerical Features** (e.g., balance, duration) were normalized using `StandardScaler` to ensure the Logistic Regression algorithm converges efficiently and without scale bias.
  - **Categorical Features** (e.g., job, education) were transformed into numerical formats via `OneHotEncoder`, systematically dropping the first column (`drop='first'`) to avoid the dummy variable trap (multicollinearity).

### 2. Model Architecture
- **Algorithm:** `LogisticRegression` via Scikit-Learn.
- **Hyperparameter Optimization:** To maximize overarching accuracy and prevent the model from overfitting to the training data, L2 Regularization was applied by setting the inverse regularization strength parameter `C=0.1`. 
- **Solver Constraints:** Solver constraints were reinforced by increasing `max_iter` to `1000` to guarantee complete mathematical convergence over the high-dimensional encoded feature space.

### 3. Training Strategy
- **Data Splitting:** The data was partitioned into an 80% training set and a 20% unseen testing set.
- **Stratification:** The `stratify=y` parameter was utilized within `train_test_split` to guarantee both the training and testing sets perfectly mirrored the exact distribution of subscribers found in the original dataset.

### 4. Evaluation
- The trained ML Pipeline was evaluated on the strictly separated 20% test dataset.
- Evaluated on generalized overarching Accuracy, supplemented by Precision, Recall, and F1-Scores.
- A visual Confusion Matrix was generated to clearly isolate True Positives versus False Alarms.


## Findings
- **Data Pipeline Efficiency:** Utilizing Scikit-Learn's `ColumnTransformer` and `Pipeline` established a robust framework completely free of data leakage, making it highly scalable for future data.
- **Accuracy Optimization:** By carefully tuning the regularization parameter (`C=0.1`) and optimizing for raw accuracy over balanced class weights, the Logistic Regression model successfully breached the **~90% accuracy** threshold.
- **Categorical Handling:** Implementing `drop='first'` during one-hot encoding proved essential in stabilizing the logistic regression coefficients by eliminating perfectly collinear features.


## Outputs
- Terminal Execution Logs
- Final Test Accuracy Score (~90.04%)
- Precision, Recall, and F1-Score Classification Report
- Visual Confusion Matrix Chart


## Usage
1. Open the Jupyter Notebook/Python script in Google Colab or your local IDE.
2. The script will automatically download and extract the `bank-full.csv` dataset from Google Drive.
3. Run all cells sequentially.
4. View generated data frames, training logs, classification reports, and matplotlib evaluation curves.
