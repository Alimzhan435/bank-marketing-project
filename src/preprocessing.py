import pandas as pd
import zipfile

def load_data(zip_path, csv_name):
    """
    ZIP файлдан CSV деректерін жүктеу
    """
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall('data/raw/')
    df = pd.read_csv(f'data/raw/{csv_name}', sep=';')
    return df


def preprocess_data(df):
    """
    Деректерді тазалау және модельге дайындау
    """
    df = df.copy()

    # Мақсатты айнымалыны кодтау
    df['y'] = df['y'].map({'yes': 1, 'no': 0})

    # Feature Engineering: жас топтары
    df['age_group'] = pd.cut(
        df['age'],
        bins=[0, 25, 40, 60, 120],
        labels=['young', 'adult', 'middle', 'senior']
    )

    # Feature Engineering: байланыс қарқындылығы
    df['contact_intensity'] = df['campaign'] / (df['previous'] + 1)

    # Категориалды мәндерді кодтау
    df = pd.get_dummies(df, drop_first=True)

    return df

