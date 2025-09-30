# config.py

# Seed settings
RANDOM_SEED = 42

# Dataset settings (Training and Testing sizes, use None to indicate full dataset)
TRAIN_SIZE = 1000 
TEST_SIZE = None

# Decision Tree settings
DECISION_TREE_PARAMS = {
    "criterion": "entropy",
    "random_state": RANDOM_SEED
}

# Random Forest settings
RANDOM_FOREST_PARAMS = {
    # Can change to experiment with different parameters
    "n_estimators": 100,   
    "max_features": "sqrt",
    "random_state": RANDOM_SEED
}
