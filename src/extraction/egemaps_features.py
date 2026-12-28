import opensmile 

smile = opensmile.Smile(
    feature_set=opensmile.FeatureSet.eGeMAPSv02,
    feature_level=opensmile.FeatureLevel.Functionals
)

def extract_egemaps_features(audio, sample_rate):
    features = smile.process_signal(audio, sample_rate)

    return features.iloc[0].to_numpy(dtype=float)