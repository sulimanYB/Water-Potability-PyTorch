import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


# Custom PyTorch dataset
class WaterDataset(Dataset):
    def __init__(self, dataframe):
        super().__init__()

        self.features = torch.tensor(
            dataframe.drop(columns="Potability").values,
            dtype=torch.float32
        )

        self.labels = torch.tensor(
            dataframe["Potability"].values,
            dtype=torch.float32
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


# Split the dataset into training, validation and test sets
def split_data(df, random_state=42):

    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df["Potability"],
        random_state=random_state
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["Potability"],
        random_state=random_state
    )

    return train_df, val_df, test_df


# Impute missing values and standardise numerical features
def preprocess_data(train_df, val_df, test_df):

    features = train_df.columns.drop("Potability")

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    # Fit preprocessing on training data only
    X_train = imputer.fit_transform(train_df[features])
    X_train = scaler.fit_transform(X_train)

    # Apply the fitted transformations to unseen data
    X_val = scaler.transform(
        imputer.transform(val_df[features])
    )

    X_test = scaler.transform(
        imputer.transform(test_df[features])
    )

    # Reconstruct DataFrames for WaterDataset
    train = pd.DataFrame(X_train, columns=features)
    val = pd.DataFrame(X_val, columns=features)
    test = pd.DataFrame(X_test, columns=features)

    train["Potability"] = train_df["Potability"].values
    val["Potability"] = val_df["Potability"].values
    test["Potability"] = test_df["Potability"].values

    return train, val, test, imputer, scaler


# Create PyTorch DataLoaders
def create_dataloaders(train_df, val_df, test_df, batch_size=32):

    train_loader = DataLoader(
        WaterDataset(train_df),
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        WaterDataset(val_df),
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        WaterDataset(test_df),
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, test_loader