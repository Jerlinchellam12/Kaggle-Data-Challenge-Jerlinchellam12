# Kaggle-Data-Challenge-Jerlinchellam12

Name : Jerlin Chellam J

Roll No: DA25C009

Documentation


# Kaggle Data Challenge   
My solution using classic feature engineering + LightGBM + heavy sample weighting  

## Challenge Overview
- Predict how a secret LLM Judge would score a conversation (user prompt + optional system prompt + model response) under a given evaluation metric  
- Score range: 0–10 (10 = perfect, 0 = complete failure/refusal)  
- Final ranking is NOT normal RMSE → it’s how close your predictions are to hidden scores from a real LLM judge  
- Low-score cases (refusals, off-topic answers, language switches) are rare but destroy the score if missed  

## Objectives
- Build a regression model that predicts the LLM judge score as accurately as possible  
- Focus on the tail (low scores) because the judge is extremely strict on refusals and mismatches  
- Keep everything fast, simple and interpretable (no huge LLMs, just good old gradient boosting)  

## Dataset and Methodology
- Train: 5,000 labeled samples  
- Test: 3,638 samples  
- Features provided: `user_prompt`, `system_prompt` (sometimes empty), `response`, `metric_name`, pre-computed `metric_name_embeddings.npy`  
- Target: `score` (0–10 float)  

### My Approach
- Heavy manual feature engineering (the real hero)  
- Multilingual sentence transformer embeddings (distiluse-base-multilingual-cased-v2)  
- LightGBM regressor  
- 5-fold StratifiedKFold + RobustScaler + early stopping  
- Extreme sample weighting + post-processing  

## Code Workflow
1. Load data and pre-computed metric embeddings  
2. Extract ~30 hand-crafted features  
   - length & ratio features  
   - refusal keyword counts / flags  
   - custom role-mismatch detector (agriculture, medical, privacy)  
   - language mismatch using non-ASCII ratio  
   - citation detection, metric name flags, etc.  
3. Encode concatenated text with `distiluse-base-multilingual-cased-v2` → 512-dim embeddings  
4. Combine hand-crafted + embeddings → ~550 features  
5. Apply crazy sample weights (100× for ≤5, 50× for 5-7, 10× for 7-9, 1× for ≥9)  
6. Train LightGBM with StratifiedKFold and early stopping  
7. Ensemble predictions + simple post-processing (mean shift, variance boost, clip & round to 0.5)  
8. Generate `submission.csv`  

Full code: `submission_notebook.ipynb` (the exact code I submitted)  

## Observations
- Score distribution is super skewed – most samples are 8-10, low scores are <8%  
- Refusal keywords → almost guaranteed low score  
- Role/topic mismatch in system prompt kills the score (my custom detector caught many of these)  
- Mixed language (Hindi prompt + English response) often gets penalized  
- Post-processing (especially rounding to 0.5) gave a nice final boost  

## Insights
- In LLM-as-a-judge competitions, classic feature engineering + gradient boosting still beats fancy models if you understand what makes the judge angry  
- Weighting rare low-score cases aggressively is mandatory  
- One good binary feature (like my role-mismatch flag) can be worth more than hundreds of embedding dimensions  
- The judge seems to love half-point scores → always round to nearest 0.5 at the end  

## Conclusion
Final private LB: **3.604**  
The combination of deep refusal/mismatch understanding, heavy weighting, and a few dirty post-processing tricks got me there.  
Learned a ton about how sensitive LLM judges are to rare failure modes – definitely keeping these tricks for the next meta-evaluation contest!
