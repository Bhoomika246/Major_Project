import pandas as pd

def load_data(path):
    df = pd.read_csv(path)
    print(f"Loaded data from {path}, shape: {df.shape}")
    df = df.drop_duplicates()
    print(f"After drop_duplicates: {df.shape}")
    return df

def preprocess(df):
    # Explicit mappings for categorical columns
    df['Sex'] = df['Sex'].map({'m': 1, 'f': 0})
    df['Jaundice'] = df['Jaundice'].map({'yes': 1, 'no': 0})
    df['Family_ASD'] = df['Family_ASD'].map({'yes': 1, 'no': 0})
    df['Class'] = df['Class'].map({'YES': 1, 'NO': 0})
    
    # Drop any remaining NaNs after mapping
    df = df.dropna()
    
    return df
