import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings('ignore')

# Load the data
train = pd.read_csv(r'D:\Users\Documents\Python\titanic\train.csv')
test = pd.read_csv(r'D:\Users\Documents\Python\titanic\test.csv')

# Store test PassengerId for submission
test_ids = test['PassengerId']

# Combine train and test for preprocessing
full_data = [train, test]

# Feature Engineering
for dataset in full_data:
    # Extract Title from Name
    dataset['Title'] = dataset['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    
    # Replace rare titles
    dataset['Title'] = dataset['Title'].replace(['Lady', 'Countess', 'Capt', 'Col',
                                                   'Don', 'Dr', 'Major', 'Rev', 'Sir',
                                                   'Jonkheer', 'Dona'], 'Rare')
    dataset['Title'] = dataset['Title'].replace('Mlle', 'Miss')
    dataset['Title'] = dataset['Title'].replace('Ms', 'Miss')
    dataset['Title'] = dataset['Title'].replace('Mme', 'Mrs')
    
    # Map titles to numbers
    title_mapping = {"Mr": 1, "Miss": 2, "Mrs": 3, "Master": 4, "Rare": 5}
    dataset['Title'] = dataset['Title'].map(title_mapping)
    dataset['Title'] = dataset['Title'].fillna(0)
    
    # Map Sex to numbers
    dataset['Sex'] = dataset['Sex'].map({'female': 0, 'male': 1})
    
    # Fill missing Age values with median by Title and Pclass
    dataset['Age'].fillna(dataset.groupby(['Title', 'Pclass'])['Age'].transform('median'), inplace=True)
    dataset['Age'].fillna(dataset['Age'].median(), inplace=True)
    
    # Create Age bands
    dataset['AgeBand'] = pd.cut(dataset['Age'], 5, labels=[0, 1, 2, 3, 4])
    
    # Fill missing Fare with median
    dataset['Fare'].fillna(dataset['Fare'].median(), inplace=True)
    
    # Create Fare bands
    dataset['FareBand'] = pd.qcut(dataset['Fare'], 4, labels=[0, 1, 2, 3], duplicates='drop')
    
    # Fill missing Embarked with most common value
    dataset['Embarked'].fillna(dataset['Embarked'].mode()[0], inplace=True)
    dataset['Embarked'] = dataset['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})
    
    # Family Size
    dataset['FamilySize'] = dataset['SibSp'] + dataset['Parch'] + 1
    
    # IsAlone
    dataset['IsAlone'] = 0
    dataset.loc[dataset['FamilySize'] == 1, 'IsAlone'] = 1

# Select features for training
feature_cols = ['Pclass', 'Sex', 'Age', 'Fare', 'Embarked', 
                'Title', 'FamilySize', 'IsAlone', 'AgeBand', 'FareBand']

X_train = train[feature_cols]
y_train = train['Survived']
X_test = test[feature_cols]

# Train Random Forest model
rf_model = RandomForestClassifier(n_estimators=100, 
                                   max_depth=5,
                                   min_samples_split=10,
                                   min_samples_leaf=5,
                                   random_state=42)

# Fit the model
rf_model.fit(X_train, y_train)

# Cross-validation score
cv_scores = cross_val_score(rf_model, X_train, y_train, cv=5)
print(f"Cross-validation scores: {cv_scores}")
print(f"Mean CV score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# Make predictions
predictions = rf_model.predict(X_test)

# Create submission file
submission = pd.DataFrame({
    'PassengerId': test_ids,
    'Survived': predictions
})

submission.to_csv('submission.csv', index=False)
print("\nSubmission file created: submission.csv")
print(f"Predicted {sum(predictions)} survivors out of {len(predictions)} passengers")

# Feature importance
feature_importance = pd.DataFrame({
    'Feature': feature_cols,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nFeature Importance:")
print(feature_importance.to_string(index=False))