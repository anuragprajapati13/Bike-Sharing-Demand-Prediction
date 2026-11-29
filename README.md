Bike Sharing Demand Prediction using PySpark
An end-to-end machine learning project that predicts hourly bike rental demand using Apache Spark and PySpark MLlib. The project compares Linear Regression and Random Forest Regression to forecast demand from weather, calendar and time-based features.
Project overview
Bike-sharing demand changes throughout the day depending on weather conditions, commuting hours, holidays and seasonal patterns. Accurate demand forecasting can help bike-sharing operators plan bike availability and redistribution, reduce shortages and improve rider experience.

This project develops a scalable and reusable machine learning pipeline for data preprocessing, feature engineering, model training, evaluation and prediction on new data.
Objectives
- Process hourly bike-sharing data using Apache Spark DataFrames.
- Clean and transform the dataset and engineer time-based features.
- Build and compare Linear Regression and Random Forest models.
- Evaluate performance using RMSE, MAE and R².
- Save the trained models and feature pipeline for future predictions.
Dataset
The project uses the UCI Bike Sharing Dataset, which contains hourly rental records from Capital Bikeshare in Washington, D.C., for 2011–2012.
Attribute	Details
Dataset file	hour.csv
Total records	17,379
Original columns	17
Training records	13,891
Testing records	3,488
Target variable	cnt (total hourly bike rentals)
Train-test split	Chronological 80:20


Input features include hour, weekday, season, month, holiday, working day, temperature, humidity, wind speed and weather conditions.

The casual and registered columns are excluded from the input features because their sum is the target variable (cnt), preventing data leakage.
Technologies used
- Python
- Apache Spark 3.5.3 (PySpark)
- Spark SQL and DataFrame API
- Spark MLlib
- Pandas
- Matplotlib
- Seaborn
- Jupyter Notebook
Project workflow
1. Data loading and cleaning: Load hour.csv into a Spark DataFrame, parse dates, cast attributes and check for invalid records.
2. Feature engineering: Derive day-of-year and cyclical sine/cosine features for hour and annual seasonality.
3. Chronological splitting: Use earlier dates for training and later dates for testing to avoid future data leakage.
4. Feature preprocessing: Apply StringIndexer, OneHotEncoder and VectorAssembler to produce a 50-dimensional feature vector.
5. Model training: Train Linear Regression and Random Forest Regression using Spark MLlib.
6. Model evaluation: Compare RMSE, MAE and R² and examine performance during high- and low-demand hours.
7. Visualization: Generate actual-vs-predicted plots and a correlation heatmap.
8. Model persistence and prediction: Save the fitted pipeline and models, reload them, validate predictions and forecast demand on new hourly inputs.
Machine learning models
Model	Configuration
Linear Regression	100 iterations, regularization parameter 0.01
Random Forest Regressor	100 trees, maximum depth 12, random seed 42


Results
Performance on the chronological test set of 3,488 hourly records:
Model	RMSE	MAE	R²
Linear Regression	163.606	122.327	0.449
Random Forest Regressor	79.257	53.317	0.871


Random Forest performed better, reducing RMSE by approximately 52% and MAE by approximately 56% compared with Linear Regression. Its R² score of 0.871 means that it explained about 87.1% of the variation in hourly rental demand on the test set.

The saved models were also checked using a seven-record CSV extracted from the test set. This small sample demonstrates the prediction workflow; the full test-set metrics above provide the more reliable measure of performance.
Expected project structure
Bike-Sharing-Demand-Prediction/
├── 01_bike_training.ipynb
├── 02_bike_validation.ipynb
├── hour.csv
├── bike_validation_7.csv
├── bike_feature_pipeline/
├── bike_lr_model/
├── bike_rf_model/
└── README.md
The validation CSV and saved model directories are generated when the training notebook runs. The dataset file can be downloaded from UCI.
How to run
1. Install the dependencies
Ensure Python, Java and Jupyter Notebook are installed and Java is configured correctly.
pip install pyspark==3.5.3 pandas numpy matplotlib seaborn jupyter pyarrow
2. Obtain the dataset
Download the Bike Sharing Dataset from the UCI repository and place hour.csv in the same directory as the notebooks.
3. Train the models
Launch Jupyter Notebook:
jupyter notebook
Open 01_bike_training.ipynb and run all cells in order. This notebook preprocesses the data, trains both models, displays evaluation metrics and visualizations, and saves the feature pipeline, models and validation CSV.
4. Validate and predict
Open 02_bike_validation.ipynb and run all cells in order. The notebook loads the saved models and supports demand prediction for new hourly records without the target column.
Example prediction
After running the validation notebook, use the reusable prediction function:
new_data = [
    {
        "date": "2012-12-20",
        "season": 1,
        "yr": 1,
        "mnth": 12,
        "hr": 8,
        "holiday": 0,
        "weekday": 4,
        "workingday": 1,
        "weathersit": 1,
        "temp": 0.30,
        "atemp": 0.2879,
        "hum": 0.60,
        "windspeed": 0.15
    }
]

predictions = predict_new_bike_data(
    new_data, model_name="Random Forest"
)

predictions.show()
The function performs input validation, applies the saved feature pipeline and generates predicted hourly rentals. Weather-related numeric inputs are normalized to the range 0–1, following the dataset format.
Business applications
- Bike availability and redistribution planning
- Peak-hour demand forecasting
- Maintenance and staffing schedules
- Resource allocation and operational decision-making
The model forecasts total hourly system demand; station-level allocation would require station-level data.
Future scope
- Hyperparameter tuning and time-aware cross-validation
- Gradient-Boosted Trees and lag-based demand features
- Integration with live weather and rental data
- Deployment on a multi-node Spark cluster
- Interactive forecasting dashboard
Conclusion
The project demonstrates how Apache Spark can support a scalable, reusable machine learning workflow for demand forecasting. Random Forest Regression achieved the strongest test-set performance, making it the preferred model in this comparison.
Author
Anurag Prajapati
B.Tech Computer Science and Engineering
Lovely Professional University
- GitHub: anuragprajapati13
- LinkedIn: Anurag Prajapati
