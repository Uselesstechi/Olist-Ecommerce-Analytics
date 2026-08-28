# 🇧🇷 Brazilian E-Commerce Data Analytics & Machine Learning Pipeline

> **An end-to-end Data Analytics & Machine Learning project built on the Brazilian Olist E-Commerce dataset — transforming raw relational data into statistically validated business insights and predictive models.**

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas)](https://pandas.pydata.org/)
[![Scikit--Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?logo=scikit-learn)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-ML-EC4E02)](https://xgboost.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-ML-FFCC00)](https://catboost.ai/)

---

## 📌 Project Overview

This project performs a complete analysis of the **Brazilian Olist E-Commerce dataset**, covering the entire data science lifecycle:

**Raw Data → Data Understanding → Cleaning → EDA → Statistical Validation → Feature Engineering → Machine Learning → Model Evaluation**

The dataset consists of multiple interconnected tables containing information about:

* Customers
* Orders
* Order items
* Payments
* Products
* Sellers
* Reviews
* Geolocation
* Product categories

Rather than treating the dataset as a single flat table, the project first reconstructs the underlying **relational data model**, establishes relationships between entities, and then builds an analytical dataset for downstream modeling.

---

# 🎯 Business Objectives

The project focuses on two major business problems:

### 1. Customer Satisfaction Prediction

> **Can we predict whether a customer is likely to leave a positive review based on order, payment, delivery, and customer-level information?**

This can help businesses identify factors associated with poor customer experiences and prioritize customer-retention efforts.

### 2. Delivery Time Prediction

> **Can we predict how many days an order will take to reach the customer?**

Accurate delivery-time estimation can help improve logistics planning, customer communication, and operational decision-making.

---

# 🏗️ End-to-End Data Science Pipeline

```text
                ┌──────────────────────┐
                │   Raw Olist Data     │
                │   Multiple CSVs       │
                └──────────┬───────────┘
                           │
                           ▼
                ┌──────────────────────┐
                │  Data Understanding  │
                │ Keys & Relationships │
                └──────────┬───────────┘
                           │
                           ▼
                ┌──────────────────────┐
                │    Data Cleaning     │
                │ Missing Data / Types │
                │ Referential Integrity│
                └──────────┬───────────┘
                           │
                           ▼
                ┌──────────────────────┐
                │         EDA          │
                │ Trends & Patterns    │
                └──────────┬───────────┘
                           │
                           ▼
                ┌──────────────────────┐
                │ Statistical Testing  │
                │ Hypothesis Validation│
                └──────────┬───────────┘
                           │
                           ▼
                ┌──────────────────────┐
                │ Feature Engineering  │
                │ Transformations      │
                └──────────┬───────────┘
                           │
                           ▼
             ┌─────────────┴─────────────┐
             │                           │
             ▼                           ▼
     Classification                 Regression
     Customer Satisfaction          Delivery Time
             │                           │
             ▼                           ▼
     Model Comparison              Model Comparison
             │                           │
             └─────────────┬─────────────┘
                           ▼
                ┌──────────────────────┐
                │ Model Evaluation     │
                │ ROC-AUC / R² / MAE   │
                └──────────────────────┘
```

---

# 📂 Project Structure

```text
Brazilian-Ecommerce-Analytics/
│
├── data/
│   ├── customers.csv
│   ├── orders.csv
│   ├── order_items.csv
│   ├── order_payments.csv
│   ├── order_reviews.csv
│   ├── products.csv
│   ├── sellers.csv
│   ├── geolocation.csv
│   └── product_category_name_translation.csv
│
├── notebooks/
│   ├── 01_Data_Understanding.ipynb
│   ├── 02_Data_Cleaning.ipynb
│   ├── 03_EDA.ipynb
│   ├── 04_Statistics.ipynb
│   ├── 05_Feature_engineering.ipynb
│   └── 06_Machine_Learning.ipynb
│
├── outputs/
│   ├── models/
│   ├── figures/
│   └── processed_data/
│
├── requirements.txt
└── README.md
```

---

# 🔍 Notebook Breakdown

## 01 — Data Understanding

**Objective:** Understand the structure and relationships within the Olist relational database.

### Key Work

* Inspected individual datasets and schemas
* Identified primary keys
* Identified foreign-key relationships
* Distinguished fact and dimension tables
* Analyzed cardinality and relationships
* Checked duplicate records
* Examined data distributions and categorical variables

### Result

Established a relational understanding of the dataset before performing transformations or analysis.

---

## 02 — Data Cleaning

**Objective:** Produce a reliable analytical dataset while preserving meaningful information.

### Key Work

* Missing-value analysis
* Duplicate detection
* Datetime standardization
* Data-type correction
* Referential integrity validation
* Inconsistent category handling
* Outlier investigation
* Delivery-time calculation

Example transformation:

```python
orders["delivery_days"] = (
    orders["order_delivered_customer_date"]
    - orders["order_purchase_timestamp"]
).dt.days
```

Rather than blindly dropping missing values, missingness was investigated to determine whether it represented genuine business conditions or data-quality issues.

---

# 📊 03 — Exploratory Data Analysis

The EDA phase investigates the major drivers of revenue, customer experience, and logistics performance.

### Areas Analyzed

* Monthly revenue trends
* Order-status distribution
* Payment-method usage
* Customer spending behavior
* Product-category performance
* Seller performance
* Delivery-time distributions
* Review-score distributions
* Geographic patterns
* Cancellation patterns

### Example Business Questions

> Which payment methods contribute the most transaction volume?

> Which product categories generate the highest revenue?

> Does delivery delay influence customer satisfaction?

> Which customer segments contribute disproportionately to revenue?

---

# 📐 04 — Statistical Analysis

EDA identifies patterns. Statistical testing determines whether those patterns are likely to be meaningful.

The project applies:

| Method                  | Purpose                                                  |
| ----------------------- | -------------------------------------------------------- |
| **T-Test**              | Compare means between two groups                         |
| **ANOVA**               | Compare means across multiple groups                     |
| **Chi-Square Test**     | Test association between categorical variables           |
| **Pearson Correlation** | Measure linear relationships between numerical variables |

### Example Hypothesis

**H₀:** Payment method and review score are independent.

**H₁:** Payment method and review score are associated.

Statistical significance is evaluated using an appropriate significance threshold rather than relying solely on visual patterns.

---

# ⚙️ 05 — Feature Engineering

The raw dataset cannot be directly fed into most machine-learning models.

Features were engineered from:

### 🕒 Temporal Information

* Purchase month
* Purchase day
* Day of week
* Delivery duration
* Cyclical time encoding

### 👤 Customer-Level Features

* Total orders
* Total spending
* Average order value
* Previous purchase behavior

### 🏪 Seller-Level Features

* Seller order count
* Average delivery performance
* Seller-level aggregation metrics

### 📦 Order-Level Features

* Number of items
* Payment value
* Freight value
* Estimated vs. actual delivery behavior

### 🔢 Encoding & Scaling

* One-hot encoding
* Numerical scaling
* Cyclical datetime transformation
* Train/test separation

---

# 🤖 06 — Machine Learning

Two independent predictive problems were developed.

---

## Task 1 — Customer Satisfaction Classification

### Objective

Predict whether an order will receive a **positive customer review**.

### Target

```text
Positive Review → 1
Negative Review → 0
```

### Models Evaluated

* Logistic Regression
* Decision Tree
* Random Forest
* XGBoost
* CatBoost

### Model Performance

| Model               |    ROC-AUC |
| ------------------- | ---------: |
| Logistic Regression | **0.8685** |
| Decision Tree       | **0.7646** |
| Random Forest       | **0.8896** |
| XGBoost             | **0.8980** |
| **CatBoost**        | **0.9016** |

### 🏆 Best Model

**CatBoost Classifier**

**ROC-AUC: 0.9016**

The model demonstrated the strongest ability to distinguish between positive and negative customer outcomes among the evaluated models.

---

# 🚚 Task 2 — Delivery Time Regression

### Objective

Predict the number of days required to deliver an order.

### Target

```text
Delivery Time = Delivered Date − Purchase Date
```

### Models Evaluated

* Linear Regression
* Decision Tree Regressor
* Random Forest Regressor
* Gradient-Boosting Models

### 🏆 Best Model

**Random Forest Regressor**

| Metric  |        Result |
| ------- | ------------: |
| **R²**  |    **0.4832** |
| **MAE** | **3.93 days** |

The results indicate that non-linear tree-based models capture delivery-time relationships more effectively than simple linear models.

---

# 📈 Key Business Insights

### 💳 Payment Behavior

Credit cards represent the dominant payment method within the dataset, making payment behavior an important component of overall transaction analysis.

### 👑 Revenue Concentration

A relatively small group of high-value customers contributes disproportionately to overall revenue, suggesting opportunities for customer segmentation and targeted retention strategies.

### ⭐ Customer Reviews

Customers leaving lower review scores demonstrate different review-writing behavior compared with highly satisfied customers. Statistical testing was used to validate observed relationships rather than relying solely on descriptive analysis.

### 🚚 Logistics

Delivery performance is strongly influenced by multiple interacting factors, including geography, seller characteristics, product characteristics, and order conditions.

Tree-based ensemble models therefore outperform simpler linear approaches when modeling delivery duration.

---

# 🧠 What This Project Demonstrates

This project demonstrates practical experience with:

### Data Engineering

* Relational datasets
* Primary/foreign keys
* Multi-table joins
* Referential integrity
* Data validation

### Data Analytics

* Exploratory Data Analysis
* Aggregation
* GroupBy analysis
* Time-series analysis
* Customer segmentation
* Business KPI analysis

### Statistics

* Hypothesis testing
* T-tests
* ANOVA
* Chi-Square
* Correlation analysis

### Machine Learning

* Classification
* Regression
* Feature engineering
* Train/test splitting
* Scaling
* Encoding
* Model comparison
* Hyperparameter experimentation
* Performance evaluation

### Model Evaluation

* ROC-AUC
* Precision
* Recall
* R²
* MAE
* Overfitting analysis

---

# 🛠️ Technology Stack

| Category                | Technologies        |
| ----------------------- | ------------------- |
| **Language**            | Python 3            |
| **Data Manipulation**   | Pandas, NumPy       |
| **Visualization**       | Matplotlib, Seaborn |
| **Statistics**          | SciPy               |
| **Machine Learning**    | Scikit-Learn        |
| **Gradient Boosting**   | XGBoost, CatBoost   |
| **Model Serialization** | Joblib              |
| **Environment**         | Jupyter Notebook    |

---

# 🚀 Installation & Usage

## 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Brazilian-Ecommerce-Analytics
```

## 2. Install Dependencies

```bash
pip install -r requirements.txt
```

Or:

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn xgboost catboost joblib
```

## 3. Add the Dataset

Download the public **Brazilian E-Commerce by Olist** dataset and place the CSV files inside:

```text
data/
```

Expected structure:

```text
data/
├── customers.csv
├── orders.csv
├── order_items.csv
├── order_payments.csv
├── order_reviews.csv
├── products.csv
├── sellers.csv
└── geolocation.csv
```

## 4. Run the Notebooks

Execute the notebooks sequentially:

```text
01 → 02 → 03 → 04 → 05 → 06
```

This ensures that cleaned datasets and engineered features are available for downstream analysis.

---

# 📊 Final Results

### Customer Satisfaction

```text
Best Model      : CatBoost Classifier
ROC-AUC         : 0.9016
Problem Type    : Binary Classification
```

### Delivery Prediction

```text
Best Model      : Random Forest Regressor
R²              : 0.4832
MAE             : 3.93 days
Problem Type    : Regression
```

---

# 🔬 Future Improvements

Potential extensions to the project include:

* Hyperparameter optimization using Optuna
* SHAP-based model explainability
* Feature importance analysis
* Cross-validation
* Model calibration
* Handling class imbalance using advanced sampling techniques
* Geographic feature engineering
* Automated ML pipelines
* Experiment tracking with MLflow
* Deployment through FastAPI or Streamlit
* Interactive business dashboard using Power BI
* Cloud deployment for real-time predictions

---

# 📚 Dataset

The project uses the publicly available **Brazilian E-Commerce Public Dataset by Olist**, containing anonymized information about orders, customers, sellers, products, payments, reviews, and logistics.

---

# 👨‍💻 Author

**Sohom Bhowmick**

Electrical Engineering | Data Analytics | Machine Learning | Software Development

---

## ⭐ Project Highlights

> **End-to-end data science pipeline**
> **9+ interconnected relational datasets**
> **Statistical hypothesis testing**
> **Classification + Regression**
> **5 ML algorithms benchmarked**
> **ROC-AUC: 0.9016**
> **Delivery MAE: 3.93 days**

If you found this project useful, consider ⭐ starring the repository.
