# AutoML Comparison Report

## Dataset
- Name: Breast Cancer Wisconsin (Diagnostic)
- Samples: 569
- Features: 30
- Target classes: ['malignant', 'benign']

## Tools Chosen
- LazyPredict: quick baseline model selection across many classic classifiers.
- Optuna: hyperparameter optimization using Bayesian/TPE search.
- RandomizedSearchCV: automated hyperparameter search using random sampling.

## Results
### LazyPredict
- Best model: PassiveAggressiveClassifier
- Metrics: {"accuracy": 0.9912, "balanced_accuracy": 0.9881, "f1_weighted": 0.9912}

### Optuna
- Best model: logistic_regression
- Metrics: {"accuracy": 0.9825, "f1": 0.9861, "roc_auc": 0.9964, "cv_accuracy": 0.9824}

### RandomizedSearchCV
- Best model: RandomForestClassifier
- Metrics: {"accuracy": 0.9561, "f1": 0.9655, "roc_auc": 0.9937, "cv_accuracy": 0.9604}

## Best Performer
- LazyPredict with PassiveAggressiveClassifier achieved the strongest test accuracy of 0.9912.
