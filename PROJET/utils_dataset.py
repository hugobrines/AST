import pandas as pd
import numpy as np

def initialize_data() :
    df = pd.read_csv("data.csv")
    return df

def pretraitements_df(df) :
    
    # On map diagnosis
    df['diagnosis'] = df['diagnosis'].map({'M': 0, 'B': 1})

    # On supprime la colonne inutile
    df = df.drop(["Unnamed: 32", "id"], axis=1)
    
    return df

def X_y_split(df) :
    X = df.drop("diagnosis", axis=1)
    y = df["diagnosis"]
    return np.array(X), np.array(y)

