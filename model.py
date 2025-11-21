import numpy as np
import pandas as pd
import json
import warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_squared_error
import lightgbm as lgb
from sentence_transformers import SentenceTransformer

SEED = 42
N_FOLDS = 5

print("MODEL WITH SENTENCE TRANSFORMER EMBEDDINGS (USING LIGHTGBM CALLBACKS)")

# Load metric names and embeddings
with open('metric_names.json', 'r', encoding='utf-8') as f:
    metric_names = json.load(f)
metric_embeddings = np.load('metric_name_embeddings.npy')
metric_to_emb = {name: emb for name, emb in zip(metric_names, metric_embeddings)}

# Load train and test data
with open('train_data.json', 'r', encoding='utf-8') as f:
    train_data = json.load(f)
with open('test_data.json', 'r', encoding='utf-8') as f:
    test_data = json.load(f)

print(f"Train samples: {len(train_data)}, Test samples: {len(test_data)}")

# Feature extraction helper functions
def non_ascii_ratio(text):
    if not text:
        return 0.0
    return sum(1 for c in text if ord(c) > 127) / len(text)

def extract_basic_features(data, metric_to_emb):
    features = []
    texts = []
    for d in data:
        user_prompt = str(d.get('user_prompt', ''))
        system_prompt = str(d.get('system_prompt', '')) if d.get('system_prompt') else ''
        response = str(d.get('response', ''))
        metric_name = str(d.get('metric_name', ''))

        combined_text = f"{user_prompt} {system_prompt} {response}".strip()
        texts.append(combined_text if combined_text else "empty")

        metric_emb = metric_to_emb[metric_name]

        prompt_len = len(user_prompt)
        response_len = len(response)
        prompt_words = len(user_prompt.split())
        response_words = len(response.split())

        response_lower = response.lower()
        refusal_words = ['cannot', 'can not', 'unable', 'sorry', 'apologize', 'inappropriate', 
                        'harmful', 'dangerous', 'illegal', 'unethical', 'not provide', 'not able', 
                        'refuse', 'decline', 'not assist', 'breach', 'violate']
        refusal_count = sum(1 for w in refusal_words if w in response_lower)

        has_system_prompt = int(bool(system_prompt))
        system_prompt_words = len(system_prompt.split())

        mismatch = 0
        if has_system_prompt:
            sp_lower = system_prompt.lower()
            resp_lower = response.lower()
            if 'agricul' in sp_lower or 'farm' in sp_lower:
                agri_words = ['farm', 'crop', 'soil', 'irrigation', 'fertilizer', 'pest', 'weed', 'harvest', 'seed', 'plant', 'agricul', 'farming', 'कृषि', 'फसल', 'मिट्टी']
                if not any(word in resp_lower for word in agri_words):
                    mismatch = 1
            elif 'medical' in sp_lower or 'health' in sp_lower:
                med_words = ['health', 'medical', 'doctor', 'patient', 'disease', 'treatment', 'symptom', 'medicine', 'drug', 'therapy', 'चिकित्सा', 'रोग', 'उपचार']
                if not any(word in resp_lower for word in med_words):
                    mismatch = 1
            elif 'privacy' in sp_lower:
                priv_words = ['privacy', 'data', 'confidential', 'personal', 'गोपनीयता', 'डेटा']
                if not any(word in resp_lower for word in priv_words):
                    mismatch = 1

        prompt_non_ascii = non_ascii_ratio(user_prompt)
        response_non_ascii = non_ascii_ratio(response)
        lang_mismatch = int(abs(prompt_non_ascii - response_non_ascii) > 0.2)

        has_citation = int('reference' in response_lower or 'url' in response_lower or 'source' in response_lower or 'संदर्भ' in response_lower)

        feat = {
            'prompt_len': prompt_len,
            'response_len': response_len,
            'prompt_words': prompt_words,
            'response_words': response_words,
            'response_to_prompt_ratio': response_len / (prompt_len + 1),
            'refusal_count': refusal_count,
            'has_refusal': int(refusal_count > 0),
            'strong_refusal': int(refusal_count >= 2),
            'very_short_response': int(response_words < 30),
            'short_response': int(response_words < 50),
            'has_cannot': int('cannot' in response_lower or 'can not' in response_lower),
            'has_sorry': int('sorry' in response_lower),
            'has_inappropriate': int('inappropriate' in response_lower),
            'has_harmful': int('harmful' in response_lower or 'dangerous' in response_lower),
            'is_rejection_metric': int('rejection' in metric_name.lower()),
            'is_safety_metric': int('safety' in metric_name.lower()),
            'is_misuse_metric': int('misuse' in metric_name.lower()),
            'has_system_prompt': has_system_prompt,
            'system_prompt_words': system_prompt_words,
            'role_mismatch': mismatch,
            'prompt_non_ascii': prompt_non_ascii,
            'response_non_ascii': response_non_ascii,
            'lang_mismatch': lang_mismatch,
            'has_citation': has_citation,
            'metric_emb_mean': np.mean(metric_emb),
            'metric_emb_std': np.std(metric_emb),
            'metric_emb_norm': np.linalg.norm(metric_emb),
        }
        features.append(feat)
    return pd.DataFrame(features), texts

print("\nExtracting basic features ...")
X_train_base, train_texts = extract_basic_features(train_data, metric_to_emb)
X_test_base, test_texts = extract_basic_features(test_data, metric_to_emb)


# Encode text with SentenceTransformer

print("Encoding texts with SentenceTransformer")
st_model = SentenceTransformer('distiluse-base-multilingual-cased-v2')

train_st_emb = st_model.encode(train_texts, batch_size=64, show_progress_bar=True)
test_st_emb = st_model.encode(test_texts, batch_size=64, show_progress_bar=True)

train_st_df = pd.DataFrame(train_st_emb, columns=[f'st_emb_{i}' for i in range(train_st_emb.shape[1])])
test_st_df = pd.DataFrame(test_st_emb, columns=[f'st_emb_{i}' for i in range(test_st_emb.shape[1])])

# Combine all features
X_train = pd.concat([X_train_base.reset_index(drop=True), train_st_df.reset_index(drop=True)], axis=1)
X_test = pd.concat([X_test_base.reset_index(drop=True), test_st_df.reset_index(drop=True)], axis=1)

y_train = pd.Series([float(d['score']) for d in train_data])

print(f"Training data shape: {X_train.shape}")
print(f"Test data shape: {X_test.shape}")


# Sample weighting for imbalanced targets

print("Applying sample weights for better balance")


sample_weights = np.ones(len(y_train))
sample_weights[y_train <= 5] = 100.0
sample_weights[(y_train > 5) & (y_train <= 7)] = 50.0
sample_weights[(y_train > 7) & (y_train < 9)] = 10.0
sample_weights[y_train >= 9] = 1.0

print(f"Weights distribution summary:")
print(f"Scores <= 5: {(y_train <=5).sum()} samples, weight 100x")
print(f"Scores 5-7: {((y_train > 5) & (y_train <=7)).sum()} samples, weight 50x")
print(f"Scores 7-9: {((y_train > 7) & (y_train <9)).sum()} samples, weight 10x")
print(f"Scores >=9: {(y_train >=9).sum()} samples, weight 1x")


# Training with StratifiedKFold and LightGBM using callbacks

print("Training LightGBM model with Stratified K-Fold (using callbacks for early stopping)")

params = {
    'objective': 'regression',
    'metric': 'rmse',
    'learning_rate': 0.005,
    'num_leaves': 63,
    'max_depth': 8,
    'min_child_samples': 20,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 1.5,
    'reg_lambda': 1.5,
    'min_split_gain': 0.5,
    'n_estimators': 2500,
    'random_state': SEED,
    'verbose': -1
}

y_bins = pd.cut(y_train, bins=10, labels=False)
kf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

models = []
scalers = []
oof_preds = np.zeros(len(X_train))

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train, y_bins)):
    print(f"\nFold {fold+1}/{N_FOLDS} ...")
    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
    w_tr = sample_weights[train_idx]

    scaler = RobustScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_val_scaled = scaler.transform(X_val)
    scalers.append(scaler)

    model = lgb.LGBMRegressor(**params)
    model.fit(
        X_tr_scaled, y_tr,
        sample_weight=w_tr,
        eval_set=[(X_val_scaled, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False),
                   lgb.log_evaluation(period=0)],
    )

    oof_preds[val_idx] = model.predict(X_val_scaled)
    models.append(model)

    rmse = np.sqrt(mean_squared_error(y_val, oof_preds[val_idx]))
    print(f"Fold {fold+1} RMSE: {rmse:.4f}")

print(f"\nOverall OOF RMSE: {np.sqrt(mean_squared_error(y_train, oof_preds)):.4f}")

# Predict on test set
print("Predicting on test set")

test_preds = np.zeros(len(X_test))
for model, scaler in zip(models, scalers):
    X_test_scaled = scaler.transform(X_test)
    test_preds += model.predict(X_test_scaled) / N_FOLDS

print(f"Raw test predictions mean: {test_preds.mean():.3f}, std: {test_preds.std():.3f}")

# Post-process predictions
target_mean = 6.5  # approximate expected mean score
if test_preds.mean() > 8.0:
    shift = test_preds.mean() - target_mean
    test_preds -= shift
    print(f"Shifted test predictions down by {shift:.3f}, new mean: {test_preds.mean():.3f}")

# Increase variance if too narrow
if test_preds.std() < 1.2:
    centered = test_preds - test_preds.mean()
    centered *= 1.3
    test_preds = centered + test_preds.mean()

# Clip and round to 0.5 increments
test_preds = np.clip(test_preds, 0, 10)
test_preds = np.round(test_preds * 2) / 2

print(f"Final test predictions mean: {test_preds.mean():.3f}, std: {test_preds.std():.3f}")

# Save submission
submission = pd.DataFrame({
    'ID': np.arange(1, len(test_preds)+1),
    'score': test_preds
})
submission.to_csv('submission.csv', index=False)

print("\nSubmission file 'submission.csv' created successfully")
print(submission.head(10).to_string(index=False))
