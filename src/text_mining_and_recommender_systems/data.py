import json

import pandas as pd

from text_mining_and_recommender_systems.constants import DATASET_PATH


def load_data() -> pd.DataFrame:
    with DATASET_PATH.open() as f:
        raw_json = json.load(f)

    records = [(model_id, offer) for model_id, offers in raw_json.items() for offer in offers]
    offers = pd.DataFrame([offer for _, offer in records])
    features = pd.DataFrame(offers.pop("featuresMap").tolist())
    features = features.rename(columns=lambda c: f"{c}_feature" if c in offers.columns else c)
    df = pd.concat([offers, features], axis=1)
    df.index = pd.Index([model_id for model_id, _ in records], name="model_id")
    return df


if __name__ == "__main__":
    df = load_data()
    print(df.head())
    print(df.shape, df.index.nunique(), "unique model IDs")
    print(df.index.value_counts().value_counts().sort_index())
